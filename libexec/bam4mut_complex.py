#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


AUTO_BARCODE_TAGS = ("CB", "CR")
AUTO_UMI_TAGS = ("UB", "UR")
FILTER_FLAG_MASK = 0x4 | 0x100 | 0x800
ORIG_QNAME_TAG = "ZQ"


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter BAM for downstream varmat generation. "
            "Select mappings under an all-alignment, primary-only, or tenx MAPQ policy; "
            "optionally write one representative per rejected QNAME/mate to an MM BAM; "
            "optionally deduplicates by barcode+UMI. "
            "Grouping uses disk-backed streaming by default; tenx without UMI/MM uses a MAPQ-255 fast path."
        )
    )
    parser.add_argument("--input-bam", required=True, help="Input BAM file.")
    parser.add_argument("--output-bam", required=True, help="Output curated BAM file.")
    parser.add_argument(
        "--mapping-policy", choices=("all", "primary", "tenx"), default="all",
        help="all: primary+secondary compete per QNAME/mate; primary: legacy primary-only; "
             "tenx: retain all MAPQ-255 primary/secondary alignments independently of NH; "
             "only QNAME groups without any MAPQ 255 are eligible for MM output.",
    )
    parser.add_argument(
        "--consider-multiple-mapping-output-bam",
        default=None,
        help=(
            "Optional BAM path for the consider_multiple_mapping branch. "
            "Rejected mapping groups are written; tenx also includes low-MAPQ-only groups. "
            "Each mate keeps one alignment by header contig order, then smallest coordinate; "
            "secondary alignments are eligible except under the primary-only policy."
        ),
    )
    parser.add_argument("--threads", type=int, default=1, help="Worker count.")
    parser.add_argument("--umi-deduplicate", action="store_true", help="Deduplicate by barcode+UMI after multi-mapping removal.")
    parser.add_argument(
        "--barcode-tag",
        default="auto",
        help="Barcode tag to use. Default: auto (CB/CR tags first, then qname fallback).",
    )
    parser.add_argument(
        "--umi-tag",
        default="auto",
        help="UMI tag to use. Default: auto (UB/UR tags first, then qname fallback).",
    )
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate files for debugging.")
    return parser.parse_args()


@dataclass
class QNameGroupStats:
    order: int
    total: int = 0
    r1: int = 0
    r2: int = 0
    other: int = 0
    paired: bool = False
    dedup_key: Optional[Tuple[str, str]] = None
    key_conflict: bool = False
    primary_count: int = 0


def classification_flag_mask(mapping_policy: str) -> int:
    # Only ASTRO's primary-only policy excludes secondary alignments.
    return FILTER_FLAG_MASK if mapping_policy == "primary" else (0x4 | 0x800)


def run_checked(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def sort_and_index_bam(input_bam: Path, output_bam: Path, threads: int) -> None:
    run_checked(
        [
            "samtools",
            "sort",
            "-m",
            "256M",
            "-@",
            str(max(1, threads)),
            "-o",
            str(output_bam),
            str(input_bam),
        ]
    )
    run_checked(["samtools", "index", "-@", str(max(1, threads)), str(output_bam)])


def fallback_from_qname(qname: str):
    if "|:_:|" in qname:
        suffix = qname.split("|:_:|", 1)[1]
        parts = [part for part in suffix.split(":") if part]
        if len(parts) >= 2:
            return parts[0], parts[1]

    patterns = (
        r"^([^:]+):([ACGTNacgtn]+)$",
        r"^([^:]+):([ACGTNacgtn]+):",
        r"^([^|]+)\|([ACGTNacgtn]+)$",
        r"^([^|]+)\|([ACGTNacgtn]+)\|",
    )
    import re

    for pattern in patterns:
        match = re.match(pattern, qname)
        if match:
            return match.group(1), match.group(2)
    return None, None


def scan_optional_fields(fields, barcode_tag: str, umi_tag: str):
    barcode = None
    umi = None

    for field in fields[11:]:
        if len(field) < 6 or field[2] != ":" or field[4] != ":":
            continue
        tag = field[:2]
        value = field[5:]
        if not value:
            continue

        if barcode is None:
            if barcode_tag == "auto":
                if tag in AUTO_BARCODE_TAGS:
                    barcode = value
            elif tag == barcode_tag:
                barcode = value

        if umi is None:
            if umi_tag == "auto":
                if tag in AUTO_UMI_TAGS:
                    umi = value
            elif tag == umi_tag:
                umi = value

    return barcode, umi


def extract_key_parts(fields, barcode_tag: str, umi_tag: str):
    barcode, umi = scan_optional_fields(fields, barcode_tag, umi_tag)
    if barcode_tag == "auto" or umi_tag == "auto":
        fallback_barcode, fallback_umi = fallback_from_qname(fields[0])
        if barcode is None and barcode_tag == "auto":
            barcode = fallback_barcode
        if umi is None and umi_tag == "auto":
            umi = fallback_umi
    return barcode, umi


def update_group_stats(stats: QNameGroupStats, fields, umi_deduplicate: bool, barcode_tag: str, umi_tag: str) -> None:
    flag = int(fields[1])
    stats.paired = stats.paired or bool(flag & 0x1)
    stats.total += 1
    if flag & 0x40:
        stats.r1 += 1
    elif flag & 0x80:
        stats.r2 += 1
    else:
        stats.other += 1

    if not flag & 0x100:
        stats.primary_count += 1
        if stats.primary_count == 1:
            # Preserve primary-tag precedence, even if a secondary was seen first.
            stats.dedup_key = None
            stats.key_conflict = False

    if umi_deduplicate and (not flag & 0x100 or not stats.primary_count):
        barcode, umi = extract_key_parts(fields, barcode_tag, umi_tag)
        if barcode and umi:
            key = (barcode, umi)
            if stats.dedup_key is None:
                stats.dedup_key = key
            elif stats.dedup_key != key:
                stats.key_conflict = True


def qname_group_is_valid(stats: QNameGroupStats) -> bool:
    if stats.paired:
        return stats.r1 <= 1 and stats.r2 <= 1 and stats.other == 0 and stats.total <= 2
    return stats.total <= 1


def open_view_reader(input_bam: Path):
    return subprocess.Popen(
        ["samtools", "view", "-@", "1", "-h", str(input_bam)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def open_bam_writer(output_bam: Path, threads: int):
    return subprocess.Popen(
        ["samtools", "view", "-u", "-@", str(max(1, threads)), "-o", str(output_bam), "-"],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def close_pipes(read_proc: subprocess.Popen, write_proc: subprocess.Popen) -> None:
    read_stderr = ""
    write_stderr = ""
    if write_proc.stdin is not None:
        write_proc.stdin.close()
    if read_proc.stderr is not None:
        read_stderr = read_proc.stderr.read()
    if write_proc.stderr is not None:
        write_stderr = write_proc.stderr.read()
    if read_proc.wait() != 0:
        raise RuntimeError(read_stderr.strip() or "samtools view reader failed")
    if write_proc.wait() != 0:
        raise RuntimeError(write_stderr.strip() or "samtools view writer failed")


def collate_bam(input_bam: Path, output_bam: Path, temp_dir: Path, threads: int, prefix_name: str) -> None:
    temp_prefix = temp_dir / prefix_name
    run_checked(
        [
            "samtools",
            "collate",
            "-u",
            "-@",
            str(max(1, threads)),
            "-o",
            str(output_bam),
            "-T",
            str(temp_prefix),
            str(input_bam),
        ]
    )


def write_fields(write_proc: subprocess.Popen, fields) -> None:
    assert write_proc.stdin is not None
    write_proc.stdin.write("\t".join(fields))
    write_proc.stdin.write("\n")


def close_read_and_writers(read_proc: subprocess.Popen, write_procs) -> None:
    read_stderr = ""
    writer_payloads = []
    for write_proc in write_procs:
        if write_proc is None:
            continue
        if write_proc.stdin is not None:
            write_proc.stdin.close()
        writer_payloads.append(
            (
                write_proc,
                write_proc.stderr.read() if write_proc.stderr is not None else "",
            )
        )
    if read_proc.stderr is not None:
        read_stderr = read_proc.stderr.read()
    if read_proc.wait() != 0:
        raise RuntimeError(read_stderr.strip() or "samtools view reader failed")
    for write_proc, write_stderr in writer_payloads:
        if write_proc.wait() != 0:
            raise RuntimeError(write_stderr.strip() or "samtools view writer failed")


def update_ref_order_from_header(raw_line: str, ref_order: dict[str, int]) -> None:
    if not raw_line.startswith("@SQ\t"):
        return
    for field in raw_line.rstrip("\n").split("\t")[1:]:
        if field.startswith("SN:"):
            sn = field[3:]
            if sn and sn not in ref_order:
                ref_order[sn] = len(ref_order)
            return


def record_category(flag: int) -> str:
    if flag & 0x40:
        return "r1"
    if flag & 0x80:
        return "r2"
    return "other"


def pick_best_indexed_record(indexed_records, ref_order: dict[str, int]):
    fallback_rank = len(ref_order) + 1
    def record_rank(item):
        idx, fields = item
        try:
            pos = int(fields[3])
        except (IndexError, ValueError):
            pos = 10**18
        return (
            ref_order.get(str(fields[2]), fallback_rank),
            pos,
            idx,
        )
    return min(
        indexed_records,
        key=record_rank,
    )


def select_consider_multiple_mapping_records(current_records, ref_order: dict[str, int]):
    indexed_by_category = {"r1": [], "r2": [], "other": []}
    for idx, fields in enumerate(current_records):
        flag = int(fields[1])
        indexed_by_category[record_category(flag)].append((idx, fields))

    selected = []
    if indexed_by_category["r1"] or indexed_by_category["r2"]:
        for key in ("r1", "r2"):
            if indexed_by_category[key]:
                selected.append(pick_best_indexed_record(indexed_by_category[key], ref_order))
    elif indexed_by_category["other"]:
        selected.append(pick_best_indexed_record(indexed_by_category["other"], ref_order))

    selected.sort(key=lambda item: item[0])
    return [fields for _, fields in selected]


def emit_group_records(
    *,
    write_proc: subprocess.Popen | None,
    records,
    qname: str,
    stats: QNameGroupStats,
    umi_deduplicate: bool,
    summary: dict[str, int],
    kept_key: str,
    pending_key: str,
    kept_without_key_key: str,
    key_conflict_key: str,
) -> None:
    if write_proc is None or not records:
        return

    if umi_deduplicate:
        if stats.key_conflict:
            summary[key_conflict_key] += 1
            for fields in records:
                write_fields(write_proc, fields)
            summary[kept_key] += 1
            return
        if stats.dedup_key is None:
            summary[kept_without_key_key] += 1
            for fields in records:
                write_fields(write_proc, fields)
            summary[kept_key] += 1
            return
        group_key = f"{stats.dedup_key[0]}:{stats.dedup_key[1]}"
        for fields in records:
            local = list(fields)
            local.append(f"{ORIG_QNAME_TAG}:Z:{qname}")
            local[0] = group_key
            write_fields(write_proc, local)
        summary[pending_key] += 1
        return

    for fields in records:
        write_fields(write_proc, fields)
    summary[kept_key] += 1


def stream_multimap_filter(
    collated_bam: Path,
    output_bam: Path,
    mm_output_bam: Path | None,
    args: argparse.Namespace,
):
    summary = {
        "seen_after_flag_filter": 0,
        "kept_qnames": 0,
        "dropped_multimap_qnames": 0,
        "pending_for_umi_dedup_qnames": 0,
        "kept_without_key_qnames": 0,
        "key_conflict_qnames": 0,
        "kept_mm_qnames": 0,
        "collapsed_multimap_qnames": 0,
        "pending_for_umi_dedup_mm_qnames": 0,
        "kept_without_key_mm_qnames": 0,
        "key_conflict_mm_qnames": 0,
    }

    read_proc = open_view_reader(collated_bam)
    write_proc = open_bam_writer(output_bam, args.threads)
    mm_write_proc = open_bam_writer(mm_output_bam, args.threads) if mm_output_bam is not None else None

    current_qname = None
    current_records = []
    current_stats: QNameGroupStats | None = None
    ref_order: dict[str, int] = {}
    flag_mask = classification_flag_mask(args.mapping_policy)

    def flush_current():
        nonlocal current_qname, current_records, current_stats
        if current_qname is None or current_stats is None:
            return

        if args.mapping_policy == "tenx":
            eligible = [fields for fields in current_records if int(fields[4]) == 255]
            accepted = bool(eligible)
            main_records = eligible
            if accepted:
                # Other mappings must not affect the accepted tenx group's UMI key.
                current_stats = QNameGroupStats(order=0)
                for fields in eligible:
                    update_group_stats(current_stats, fields, args.umi_deduplicate,
                                       args.barcode_tag, args.umi_tag)
        else:
            accepted = qname_group_is_valid(current_stats)
            main_records = current_records

        if not accepted:
            summary["dropped_multimap_qnames"] += 1
            if mm_write_proc is not None:
                mm_records = select_consider_multiple_mapping_records(current_records, ref_order)
                if mm_records:
                    summary["collapsed_multimap_qnames"] += 1
                    emit_group_records(
                        write_proc=mm_write_proc,
                        records=mm_records,
                        qname=current_qname,
                        stats=current_stats,
                        umi_deduplicate=args.umi_deduplicate,
                        summary=summary,
                        kept_key="kept_mm_qnames",
                        pending_key="pending_for_umi_dedup_mm_qnames",
                        kept_without_key_key="kept_without_key_mm_qnames",
                        key_conflict_key="key_conflict_mm_qnames",
                    )
        else:
            emit_group_records(
                write_proc=write_proc,
                records=main_records,
                qname=current_qname,
                stats=current_stats,
                umi_deduplicate=args.umi_deduplicate,
                summary=summary,
                kept_key="kept_qnames",
                pending_key="pending_for_umi_dedup_qnames",
                kept_without_key_key="kept_without_key_qnames",
                key_conflict_key="key_conflict_qnames",
            )

        current_qname = None
        current_records = []
        current_stats = None

    try:
        assert read_proc.stdout is not None
        assert write_proc.stdin is not None
        for raw_line in read_proc.stdout:
            if raw_line.startswith("@"):
                write_proc.stdin.write(raw_line)
                update_ref_order_from_header(raw_line, ref_order)
                if mm_write_proc is not None and mm_write_proc.stdin is not None:
                    mm_write_proc.stdin.write(raw_line)
                continue

            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) < 11:
                raise RuntimeError(f"Malformed collated SAM record encountered: {raw_line.rstrip()}")
            flag = int(fields[1])
            if flag & flag_mask:
                continue

            summary["seen_after_flag_filter"] += 1
            qname = fields[0]
            if current_qname is None:
                current_qname = qname
                current_stats = QNameGroupStats(order=0)
            elif qname != current_qname:
                flush_current()
                current_qname = qname
                current_stats = QNameGroupStats(order=0)

            assert current_stats is not None
            current_records.append(fields)
            update_group_stats(current_stats, fields, args.umi_deduplicate, args.barcode_tag, args.umi_tag)

        flush_current()
    finally:
        close_read_and_writers(read_proc, [write_proc, mm_write_proc])

    return summary


def strip_orig_qname_tag(fields):
    original_qname = fields[0]
    kept = fields[:11]
    for field in fields[11:]:
        if field.startswith(f"{ORIG_QNAME_TAG}:Z:"):
            original_qname = field[5:]
        else:
            kept.append(field)
    kept[0] = original_qname
    return original_qname, kept


def stream_umi_deduplicate(collated_bam: Path, output_bam: Path, threads: int):
    summary = {
        "kept_umi_groups": 0,
        "dropped_umi_duplicate_qnames": 0,
    }

    read_proc = open_view_reader(collated_bam)
    write_proc = open_bam_writer(output_bam, threads)

    current_key = None
    records_by_qname = {}

    def flush_current():
        nonlocal current_key, records_by_qname
        if current_key is None:
            return
        winner_qname = min(records_by_qname)
        for fields in records_by_qname[winner_qname]:
            write_fields(write_proc, fields)
        summary["kept_umi_groups"] += 1
        if len(records_by_qname) > 1:
            summary["dropped_umi_duplicate_qnames"] += len(records_by_qname) - 1
        current_key = None
        records_by_qname = {}

    try:
        assert read_proc.stdout is not None
        assert write_proc.stdin is not None
        for raw_line in read_proc.stdout:
            if raw_line.startswith("@"):
                write_proc.stdin.write(raw_line)
                continue

            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) < 11:
                raise RuntimeError(f"Malformed dedup SAM record encountered: {raw_line.rstrip()}")

            group_key = fields[0]
            orig_qname, restored_fields = strip_orig_qname_tag(fields)
            if current_key is None:
                current_key = group_key
            elif group_key != current_key:
                flush_current()
                current_key = group_key

            records_by_qname.setdefault(orig_qname, []).append(restored_fields)

        flush_current()
    finally:
        close_pipes(read_proc, write_proc)

    return summary


def filter_tenx_mapq(args: argparse.Namespace, output_bam: Path) -> None:
    run_checked([
        "samtools", "view", "-u", "-@", str(args.threads),
        "-q", "255", "-F", str(classification_flag_mask("tenx")),
        "-o", str(output_bam), str(args.input_bam),
    ])


def run_tenx_mapq_filter(args: argparse.Namespace, temp_dir: Path) -> None:
    log("[INFO] tenx MAPQ-255 fast path: samtools filtering without QNAME grouping.")
    filtered_bam = temp_dir / "mapq255.unsorted.bam"
    filter_tenx_mapq(args, filtered_bam)
    sort_and_index_bam(filtered_bam, Path(args.output_bam), args.threads)


def run_memory_saving(args: argparse.Namespace, temp_dir: Path) -> None:
    input_bam = Path(args.input_bam)
    qname_collated_bam = temp_dir / "qname.collated.bam"
    filtered_bam = temp_dir / ("filtered.grouped_for_umi.bam" if args.umi_deduplicate else "filtered.unsorted.bam")
    mm_output_bam = (
        Path(args.consider_multiple_mapping_output_bam)
        if args.consider_multiple_mapping_output_bam
        else None
    )
    mm_filtered_bam = None
    if mm_output_bam is not None:
        mm_filtered_bam = temp_dir / ("mm.filtered.grouped_for_umi.bam" if args.umi_deduplicate else "mm.filtered.unsorted.bam")

    if args.mapping_policy == "tenx" and mm_output_bam is None:
        log("[INFO] tenx MAPQ-255 prefilter before disk-backed UMI grouping.")
        input_bam = temp_dir / "mapq255.unsorted.bam"
        filter_tenx_mapq(args, input_bam)
    collate_bam(input_bam, qname_collated_bam, temp_dir, args.threads, "qname_collate_tmp")
    multimap_summary = stream_multimap_filter(qname_collated_bam, filtered_bam, mm_filtered_bam, args)
    log(
        "[INFO] bam4mut memory-saving multimap summary: "
        f"seen_after_flag_filter={multimap_summary['seen_after_flag_filter']}, "
        f"kept_qnames={multimap_summary['kept_qnames']}, "
        f"dropped_multimap_qnames={multimap_summary['dropped_multimap_qnames']}, "
        f"pending_for_umi_dedup_qnames={multimap_summary['pending_for_umi_dedup_qnames']}, "
        f"kept_without_key_qnames={multimap_summary['kept_without_key_qnames']}, "
        f"key_conflict_qnames={multimap_summary['key_conflict_qnames']}"
    )
    if mm_output_bam is not None:
        log(
            "[INFO] bam4mut consider_multiple_mapping summary: "
            f"kept_mm_qnames={multimap_summary['kept_mm_qnames']}, "
            f"collapsed_multimap_qnames={multimap_summary['collapsed_multimap_qnames']}, "
            f"pending_for_umi_dedup_mm_qnames={multimap_summary['pending_for_umi_dedup_mm_qnames']}, "
            f"kept_without_key_mm_qnames={multimap_summary['kept_without_key_mm_qnames']}, "
            f"key_conflict_mm_qnames={multimap_summary['key_conflict_mm_qnames']}"
        )

    if args.umi_deduplicate:
        key_collated_bam = temp_dir / "dedup_key.collated.bam"
        deduped_unsorted_bam = temp_dir / "deduped.unsorted.bam"
        collate_bam(filtered_bam, key_collated_bam, temp_dir, args.threads, "dedup_key_collate_tmp")
        umi_summary = stream_umi_deduplicate(key_collated_bam, deduped_unsorted_bam, args.threads)
        log(
            "[INFO] bam4mut memory-saving umi summary: "
            f"kept_umi_groups={umi_summary['kept_umi_groups']}, "
            f"dropped_umi_duplicate_qnames={umi_summary['dropped_umi_duplicate_qnames']}"
        )
        sort_and_index_bam(deduped_unsorted_bam, Path(args.output_bam), args.threads)
        if mm_filtered_bam is not None and mm_output_bam is not None:
            mm_key_collated_bam = temp_dir / "mm.dedup_key.collated.bam"
            mm_deduped_unsorted_bam = temp_dir / "mm.deduped.unsorted.bam"
            collate_bam(mm_filtered_bam, mm_key_collated_bam, temp_dir, args.threads, "mm_dedup_key_collate_tmp")
            mm_umi_summary = stream_umi_deduplicate(mm_key_collated_bam, mm_deduped_unsorted_bam, args.threads)
            log(
                "[INFO] bam4mut consider_multiple_mapping umi summary: "
                f"kept_umi_groups={mm_umi_summary['kept_umi_groups']}, "
                f"dropped_umi_duplicate_qnames={mm_umi_summary['dropped_umi_duplicate_qnames']}"
            )
            sort_and_index_bam(mm_deduped_unsorted_bam, mm_output_bam, args.threads)
    else:
        sort_and_index_bam(filtered_bam, Path(args.output_bam), args.threads)
        if mm_filtered_bam is not None and mm_output_bam is not None:
            sort_and_index_bam(mm_filtered_bam, mm_output_bam, args.threads)


def main() -> int:
    args = parse_args()
    if args.threads < 1:
        raise SystemExit("[ERROR] --threads must be >= 1")

    output_bam = Path(args.output_bam).resolve()
    output_bam.parent.mkdir(parents=True, exist_ok=True)
    mm_output_bam = None
    if args.consider_multiple_mapping_output_bam:
        mm_output_bam = Path(args.consider_multiple_mapping_output_bam).resolve()
        mm_output_bam.parent.mkdir(parents=True, exist_ok=True)

    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{output_bam.name}.bam4mut.",
            dir=str(output_bam.parent),
        )
    )
    log(
        "[INFO] bam4mut start: "
        f"mapping_policy={args.mapping_policy}, "
        "grouping=disk_backed, "
        f"consider_multiple_mapping={mm_output_bam is not None}, "
        f"umi_deduplicate={args.umi_deduplicate}, "
        f"barcode_tag={args.barcode_tag}, "
        f"umi_tag={args.umi_tag}"
    )

    try:
        if args.mapping_policy == "tenx" and mm_output_bam is None and not args.umi_deduplicate:
            run_tenx_mapq_filter(args, temp_dir)
        else:
            run_memory_saving(args, temp_dir)
        log(f"[INFO] bam4mut done: {output_bam}")
        if mm_output_bam is not None:
            log(f"[INFO] bam4mut consider_multiple_mapping done: {mm_output_bam}")
    finally:
        if args.keep_temp:
            log(f"[INFO] Temporary files kept at: {temp_dir}")
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
