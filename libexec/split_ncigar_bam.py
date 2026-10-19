#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from nm_provenance import MARKER, SOURCES, _identity, existing_nm, prepare_nm_bam, read_nm_provenance, recalculate_current_nm


CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


@dataclass
class SplitStats:
    contig: str
    input_records: int
    output_records: int
    split_records: int


def run_checked(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split single-end records at N CIGAR operations; preserve paired-end alignments.")
    parser.add_argument("--input-bam", required=True, help="Coordinate-sorted, indexed input BAM.")
    parser.add_argument("--output-bam", required=True, help="Output coordinate-sorted BAM.")
    parser.add_argument("--reference-fasta", help="Matching indexed FASTA; required for eager child NM/MD calculation.")
    parser.add_argument("--defer-qc-nm", action="store_true", help="Do not compute NM: retain existing QC scores and leave missing NM for candidate QC's last step.")
    parser.add_argument("--original-bam", help="Explicit original BAM to record for candidate-only NM recovery; never scanned or modified here.")
    provenance = parser.add_mutually_exclusive_group()
    provenance.add_argument("--source", choices=("original", "fragment"), help="Explicit interpretation of untagged input; existing validated provenance is preserved.")
    provenance.add_argument("--skip-qc-nm", action="store_true", help="QC disabled: update standard NM/MD without creating QC provenance tags.")
    parser.add_argument("--threads", type=int, default=1, help="Total worker count.")
    parser.add_argument("--samtools", default=os.environ.get("SAMTOOLS", "samtools"), help="samtools executable.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary per-contig BAMs.")
    return parser.parse_args()


def bam_index_candidates(bam: Path) -> list[Path]:
    candidates = [Path(str(bam) + ".bai"), Path(str(bam) + ".csi")]
    if bam.suffix == ".bam":
        candidates.extend([bam.with_suffix(".bai"), bam.with_suffix(".csi")])
    return candidates


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def read_contigs(samtools: str, bam: Path) -> list[str]:
    proc = subprocess.run(
        [samtools, "view", "-H", str(bam)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    contigs: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("@SQ\t"):
            continue
        for field in line.split("\t")[1:]:
            if field.startswith("SN:"):
                contigs.append(field[3:])
                break
    return contigs


def split_sam_record_by_n(line: str) -> list[str]:
    fields = line.rstrip("\n").split("\t")
    if len(fields) < 11:
        raise RuntimeError(f"Malformed SAM record: {line.rstrip()}")

    cigar = fields[5]
    # Keep original PE coordinates/CIGAR so overlap removal can identify mates.
    if "N" not in cigar or int(fields[1]) & 0x1:
        return [line if line.endswith("\n") else line + "\n"]

    seq = fields[9]
    qual = fields[10]
    ref_pos = int(fields[3])
    query_pos = 0
    records: list[str] = []
    ops: list[tuple[int, str]] = []
    segment_ref_start: int | None = None
    segment_query_start: int | None = None
    segment_query_end: int | None = None
    segment_has_aligned_base = False

    def flush_segment() -> None:
        nonlocal ops, segment_ref_start, segment_query_start, segment_query_end, segment_has_aligned_base
        if (
            segment_ref_start is not None
            and segment_query_start is not None
            and segment_query_end is not None
            and segment_has_aligned_base
        ):
            # Current-alignment tags cease to describe the child. Validated zN/zP
            # remain the original QC burden. Child NM/MD are computed eagerly
            # only when requested; deferred QC never trusts an inherited NM.
            new_fields = fields[:11] + [tag for tag in fields[11:] if tag[:2] not in {"NM", "MD"}]
            new_fields[3] = str(segment_ref_start)
            new_fields[5] = "".join(f"{length}{op}" for length, op in ops)
            if seq != "*":
                new_fields[9] = seq[segment_query_start:segment_query_end]
            if qual != "*":
                new_fields[10] = qual[segment_query_start:segment_query_end]
            records.append("\t".join(new_fields) + "\n")
        ops = []
        segment_ref_start = None
        segment_query_start = None
        segment_query_end = None
        segment_has_aligned_base = False

    for length_text, op in CIGAR_RE.findall(cigar):
        length = int(length_text)
        if op == "N":
            flush_segment()
            ref_pos += length
            continue
        if op == "S":
            query_pos += length
            continue
        if op in ("H", "P"):
            continue
        if op == "I" and segment_ref_start is None:
            query_pos += length
            continue

        if segment_ref_start is None:
            segment_ref_start = ref_pos
            segment_query_start = query_pos
        ops.append((length, op))

        if op in ("M", "=", "X"):
            ref_pos += length
            query_pos += length
            segment_query_end = query_pos
            segment_has_aligned_base = True
        elif op == "I":
            query_pos += length
            segment_query_end = query_pos
        elif op == "D":
            ref_pos += length

    flush_segment()
    return records


def split_contig(
    samtools: str,
    input_bam: Path,
    contig: str,
    output_bam: Path,
    tmp_dir: Path,
    sort_threads: int,
    deferred_provenance: dict | None = None,
    input_had_provenance: bool = False,
) -> SplitStats:
    unsorted_bam = tmp_dir / f"{output_bam.name}.unsorted.bam"
    view_cmd = [samtools, "view", "-h", str(input_bam), contig]
    write_cmd = [samtools, "view", "-b", "-o", str(unsorted_bam), "-"]

    view_proc = subprocess.Popen(
        view_cmd,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    write_proc = subprocess.Popen(
        write_cmd,
        stdin=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    input_records = 0
    output_records = 0
    split_records = 0
    assert view_proc.stdout is not None
    assert write_proc.stdin is not None
    try:
        for line in view_proc.stdout:
            if line.startswith("@"):
                if deferred_provenance is not None and line.startswith(MARKER):
                    continue
                write_proc.stdin.write(line)
                continue
            if deferred_provenance is not None and input_records == 0:
                write_proc.stdin.write(MARKER + json.dumps(deferred_provenance, sort_keys=True, separators=(",", ":")) + "\n")
            input_records += 1
            if deferred_provenance is not None:
                fields = line.rstrip("\n").split("\t")
                nm = existing_nm(fields)
                saved = [tag for tag in fields[11:] if tag[:2] in {"zN", "zP"}]
                if saved:
                    values = {tag[:2]: tag.split(":", 2)[2] for tag in saved}
                    valid = (len(saved) == 2 and any(tag.startswith("zN:i:") for tag in saved)
                             and values.get("zN", "").isdigit() and values.get("zP") in SOURCES)
                    # Prior preparation can record only zP for unscoreable reads.
                    missing = len(saved) == 1 and saved[0] in {"zP:Z:original", "zP:Z:fragment"}
                    if not input_had_provenance or not (valid or missing):
                        raise ValueError(f"Missing/invalid provenance or reserved zN/zP tags: {fields[0]}")
                elif nm is not None and not int(fields[1]) & 4:
                    fields += [f"zN:i:{nm}", "zP:Z:original"]
                    line = "\t".join(fields) + "\n"
            split_lines = split_sam_record_by_n(line)
            if len(split_lines) != 1 or split_lines[0] != line:
                split_records += 1
            output_records += len(split_lines)
            for split_line in split_lines:
                write_proc.stdin.write(split_line)
        if deferred_provenance is not None and input_records == 0:
            write_proc.stdin.write(MARKER + json.dumps(deferred_provenance, sort_keys=True, separators=(",", ":")) + "\n")
    except BaseException:
        view_proc.terminate()
        write_proc.terminate()
        view_proc.wait()
        write_proc.wait()
        raise
    finally:
        write_proc.stdin.close()

    view_return = view_proc.wait()
    write_return = write_proc.wait()
    if view_return != 0:
        raise RuntimeError(f"samtools view failed for contig {contig}: exit {view_return}")
    if write_return != 0:
        raise RuntimeError(f"samtools view BAM writer failed for contig {contig}: exit {write_return}")

    run_checked([samtools, "sort", "-@", str(max(1, sort_threads)), "-o", str(output_bam), str(unsorted_bam)])
    unsorted_bam.unlink(missing_ok=True)
    return SplitStats(contig, input_records, output_records, split_records)


def remove_bam_indexes(bam: Path) -> None:
    for path in bam_index_candidates(bam):
        path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    if args.threads < 1:
        raise SystemExit("[ERROR] --threads must be >= 1")
    if not args.defer_qc_nm and not args.reference_fasta:
        raise SystemExit("[ERROR] --reference-fasta is required unless --defer-qc-nm is used")

    input_bam = Path(args.input_bam).resolve()
    output_bam = Path(args.output_bam).resolve()
    if input_bam == output_bam:
        raise SystemExit("[ERROR] input and output must differ; input BAM is never overwritten")
    if not input_bam.is_file():
        raise SystemExit(f"[ERROR] missing input BAM: {input_bam}")
    if shutil.which(args.samtools) is None and not Path(args.samtools).is_file():
        raise SystemExit(f"[ERROR] samtools not found: {args.samtools}")
    output_bam.parent.mkdir(parents=True, exist_ok=True)
    work_parent = output_bam.parent
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{output_bam.name}.splitncigar.", dir=str(work_parent)))
    input_identity = _identity(input_bam)
    try:
        marker = read_nm_provenance(input_bam, args.samtools)
        deferred_provenance = None
        if args.defer_qc_nm and not args.skip_qc_nm:
            if marker is None and args.source is None:
                raise ValueError("Untagged input requires explicit --source original or --source fragment; legacy split BAMs must use fragment fallback")
            deferred_provenance = dict(marker) if marker else {
                "schema": 1, "source": args.source, "reference": {}, "input": _identity(input_bam),
                "validation": "existing_NM_accepted_without_revalidation",
            }
            deferred_provenance["deferred_missing_NM"] = True
            if args.original_bam and "original_bam" not in deferred_provenance:
                if deferred_provenance["source"] != "original":
                    raise ValueError("--original-bam requires original input provenance")
                deferred_provenance["original_bam"] = _identity(args.original_bam)
        elif not args.skip_qc_nm and marker is None:
            if args.source is None:
                raise ValueError("Untagged input requires explicit --source original or --source fragment; legacy split BAMs must use fragment fallback")
            prepared_bam = tmp_dir / "prepared.bam"
            prepare_nm_bam(input_bam, prepared_bam, args.reference_fasta,
                           source=args.source, samtools=args.samtools, threads=args.threads)
            input_bam = prepared_bam
        if not any(path.is_file() for path in bam_index_candidates(input_bam)):
            indexed_copy = tmp_dir / "indexed_input.bam"
            shutil.copyfile(input_bam, indexed_copy)
            run_checked([args.samtools, "index", "-@", str(args.threads), str(indexed_copy)])
            input_bam = indexed_copy
        contigs = read_contigs(args.samtools, input_bam)
        if not contigs:
            raise ValueError(f"No @SQ contigs found in BAM header: {input_bam}")
        workers = min(args.threads, len(contigs))
        sort_threads = max(1, args.threads // workers)
        part_paths: list[Path] = []
        futures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            for idx, contig in enumerate(contigs):
                part_bam = tmp_dir / f"{idx:05d}.{sanitize_name(contig)}.bam"
                part_paths.append(part_bam)
                futures.append(
                    executor.submit(
                        split_contig,
                        args.samtools,
                        input_bam,
                        contig,
                        part_bam,
                        tmp_dir,
                        sort_threads,
                        deferred_provenance,
                        marker is not None,
                    )
                )

            total_input = 0
            total_output = 0
            total_split = 0
            for future in concurrent.futures.as_completed(futures):
                stats = future.result()
                total_input += stats.input_records
                total_output += stats.output_records
                total_split += stats.split_records
                print(
                    "[INFO] split-n-cigar "
                    f"{stats.contig}: input={stats.input_records} "
                    f"output={stats.output_records} split={stats.split_records}",
                    file=sys.stderr,
                    flush=True,
                )

        merged_bam = tmp_dir / "merged.bam"
        if len(part_paths) == 1:
            shutil.copyfile(part_paths[0], merged_bam)
        else:
            run_checked([args.samtools, "merge", "-f", "-@", str(args.threads), str(merged_bam), *map(str, part_paths)])

        if args.defer_qc_nm:
            if _identity(args.input_bam) != input_identity:
                raise RuntimeError("Input BAM changed during deferred splitting")
            if args.original_bam and deferred_provenance is not None and not (marker and marker.get("original_bam")):
                if _identity(args.original_bam) != deferred_provenance["original_bam"]:
                    raise RuntimeError("Original BAM identity differs from recorded provenance")
            run_checked([args.samtools, "quickcheck", str(merged_bam)])
            run_checked([args.samtools, "index", "-@", str(args.threads), str(merged_bam)])
            report_path = tmp_dir / "ready.nm_provenance.json"
            if deferred_provenance is not None:
                report_path.write_text(json.dumps({
                    "schema": 1, "operation": "defer_candidate_nm", "NM_recomputed": False,
                    "existing_NM_recomputed": False, "provenance": deferred_provenance,
                }, indent=2) + "\n")
            os.replace(merged_bam, output_bam)
            remove_bam_indexes(output_bam)
            os.replace(str(merged_bam) + ".bai", str(output_bam) + ".bai")
            if deferred_provenance is not None:
                os.replace(report_path, str(output_bam) + ".nm_provenance.json")
            else:
                Path(str(output_bam) + ".nm_provenance.json").unlink(missing_ok=True)
        else:
            recalculate_current_nm(merged_bam, output_bam, args.reference_fasta,
                                   require_provenance=not args.skip_qc_nm,
                                   samtools=args.samtools, threads=args.threads)
        print(
            "[INFO] split-n-cigar summary: "
            f"input={total_input} output={total_output} split={total_split} output_bam={output_bam}",
            file=sys.stderr,
            flush=True,
        )
    finally:
        if args.keep_temp:
            print(f"[INFO] keep temp: {tmp_dir}", file=sys.stderr, flush=True)
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
