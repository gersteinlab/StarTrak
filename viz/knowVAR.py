#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import gzip
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
GTF_ATTR_RE = re.compile(r'\s*([^\s";]+)\s+"([^"]*)"')


@dataclass(frozen=True)
class Variant:
    raw: str
    chrom: str
    canonical_chrom: str
    pos: int
    ref: str
    alt: str
    kind: str
    anchor_len: int
    event_seq: str
    bam_chrom: Optional[str] = None


@dataclass(frozen=True)
class GeneInterval:
    start: int
    end: int
    gene: str
    strand: str


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Annotate multi-mapping-supported variants to genes. "
            "The script first finds BAM alignments that support each input variant, "
            "then collects all mappings from the same QNAMEs and overlaps them with the GTF. "
            "Two outputs are written: stranded and unstranded gene weights."
        )
    )
    parser.add_argument("variant_list", help="Text file with one variant per line, e.g. chr:pos:ref:alt")
    parser.add_argument("bam", help="Input BAM/SAM containing multi-mapping records")
    parser.add_argument("gtf", help="Reference GTF file")
    parser.add_argument(
        "-o",
        "--output-prefix",
        default=None,
        help="Output prefix. Defaults to <variant-list-path>.knowVAR",
    )
    parser.add_argument("--samtools", default="samtools", help="samtools executable path")
    parser.add_argument("--threads", type=int, default=1, help="Thread count passed to samtools view")
    parser.add_argument(
        "--region-batch-size",
        type=int,
        default=500,
        help="Number of variant loci per samtools region batch",
    )
    parser.add_argument(
        "--gtf-bin-size",
        type=int,
        default=100000,
        help="Bin size used for GTF interval lookup",
    )
    return parser.parse_args()


def canonical_chrom(name: str) -> str:
    text = str(name).strip()
    if not text:
        return text
    if text.lower().startswith("chr"):
        text = text[3:]
    upper = text.upper()
    if upper in {"M", "MT"}:
        return "MT"
    return text


def parse_variant_kind(ref: str, alt: str) -> Tuple[str, int, str]:
    ref_upper = ref.upper()
    alt_upper = alt.upper()
    if len(ref_upper) == len(alt_upper):
        return "substitution", len(ref_upper), alt_upper
    if len(alt_upper) > len(ref_upper) and alt_upper.startswith(ref_upper):
        return "insertion", len(ref_upper), alt_upper[len(ref_upper) :]
    if len(ref_upper) > len(alt_upper) and ref_upper.startswith(alt_upper):
        return "deletion", len(alt_upper), ref_upper[len(alt_upper) :]
    return "complex", 0, ""


def load_variants(path: Path) -> List[Variant]:
    variants: List[Variant] = []
    with open_text(path) as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split(":")
            if len(fields) != 4:
                raise ValueError(f"Invalid variant at {path}:{line_no}: {line}")
            chrom, pos_text, ref, alt = fields
            pos = int(pos_text)
            kind, anchor_len, event_seq = parse_variant_kind(ref, alt)
            variants.append(
                Variant(
                    raw=line,
                    chrom=chrom,
                    canonical_chrom=canonical_chrom(chrom),
                    pos=pos,
                    ref=ref.upper(),
                    alt=alt.upper(),
                    kind=kind,
                    anchor_len=anchor_len,
                    event_seq=event_seq.upper(),
                )
            )
    if not variants:
        raise ValueError(f"No variants loaded from {path}")
    return variants


def parse_gtf_attributes(field: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for chunk in field.strip().split(";"):
        text = chunk.strip()
        if not text:
            continue
        match = GTF_ATTR_RE.match(text)
        if match is not None:
            out[match.group(1)] = match.group(2)
            continue
        if " " in text:
            key, value = text.split(" ", 1)
            out[key.strip()] = value.strip().strip('"')
    return out


def build_gene_bins(intervals: Iterable[Tuple[str, GeneInterval]], bin_size: int) -> Dict[str, Dict[int, List[GeneInterval]]]:
    bins: Dict[str, Dict[int, List[GeneInterval]]] = defaultdict(lambda: defaultdict(list))
    for chrom, interval in intervals:
        start_bin = (interval.start - 1) // bin_size
        end_bin = (interval.end - 1) // bin_size
        chrom_bins = bins[chrom]
        for bin_id in range(start_bin, end_bin + 1):
            chrom_bins[bin_id].append(interval)
    return bins


def load_gtf_gene_bins(path: Path, bin_size: int) -> Dict[str, Dict[int, List[GeneInterval]]]:
    exon_intervals: List[Tuple[str, GeneInterval]] = []
    gene_intervals: List[Tuple[str, GeneInterval]] = []

    with open_text(path) as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if not raw_line or raw_line.startswith("#"):
                continue
            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Malformed GTF line at {path}:{line_no}")
            feature = fields[2]
            if feature not in {"exon", "gene"}:
                continue
            attrs = parse_gtf_attributes(fields[8])
            gene = attrs.get("gene_name") or attrs.get("gene_id")
            if not gene:
                continue
            chrom = canonical_chrom(fields[0])
            interval = GeneInterval(
                start=int(fields[3]),
                end=int(fields[4]),
                gene=str(gene),
                strand=fields[6].strip() or ".",
            )
            if feature == "exon":
                exon_intervals.append((chrom, interval))
            else:
                gene_intervals.append((chrom, interval))
    if exon_intervals:
        log(f"[INFO] knowVAR: using exon features from GTF ({len(exon_intervals)} intervals)")
        return build_gene_bins(exon_intervals, bin_size)
    if gene_intervals:
        log(f"[INFO] knowVAR: exon features absent; using gene features from GTF ({len(gene_intervals)} intervals)")
        return build_gene_bins(gene_intervals, bin_size)
    raise ValueError(f"No usable exon/gene annotations found in {path}")


def run_command_lines(cmd: Sequence[str]) -> Iterator[str]:
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"Command not found: {cmd[0]}") from exc
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            yield line
    finally:
        stdout = proc.stdout
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        if stdout is not None:
            stdout.close()
        return_code = proc.wait()
        if return_code != 0:
            raise RuntimeError(stderr.strip() or f"Command failed ({return_code}): {' '.join(cmd)}")


def load_bam_header_contigs(samtools: str, bam: Path, threads: int) -> List[str]:
    contigs: List[str] = []
    for line in run_command_lines([samtools, "view", "-H", "-@", str(max(1, threads)), str(bam)]):
        if not line.startswith("@SQ\t"):
            continue
        for field in line.rstrip("\n").split("\t")[1:]:
            if field.startswith("SN:"):
                contigs.append(field[3:])
                break
    if not contigs:
        raise ValueError(f"No @SQ contigs found in BAM header: {bam}")
    return contigs


def build_name_lookup(names: Iterable[str]) -> Dict[str, List[str]]:
    lookup: Dict[str, List[str]] = defaultdict(list)
    for name in names:
        lookup[canonical_chrom(name)].append(str(name))
    return lookup


def resolve_bam_chrom(raw_chrom: str, chrom_lookup: Dict[str, List[str]]) -> Optional[str]:
    direct = chrom_lookup.get(canonical_chrom(raw_chrom), [])
    if not direct:
        return None
    if raw_chrom in direct:
        return raw_chrom
    return direct[0]


def attach_bam_chroms(variants: List[Variant], bam_contigs: Iterable[str]) -> List[Variant]:
    chrom_lookup = build_name_lookup(bam_contigs)
    out: List[Variant] = []
    missing: Dict[str, int] = defaultdict(int)
    for variant in variants:
        bam_chrom = resolve_bam_chrom(variant.chrom, chrom_lookup)
        if bam_chrom is None:
            missing[variant.chrom] += 1
        out.append(
            Variant(
                raw=variant.raw,
                chrom=variant.chrom,
                canonical_chrom=variant.canonical_chrom,
                pos=variant.pos,
                ref=variant.ref,
                alt=variant.alt,
                kind=variant.kind,
                anchor_len=variant.anchor_len,
                event_seq=variant.event_seq,
                bam_chrom=bam_chrom,
            )
        )
    if missing:
        log(
            "[WARN] knowVAR: variants skipped during BAM locus search because their chromosomes "
            f"were not found in the BAM header: {dict(sorted(missing.items()))}"
        )
    return out


def chunked(items: Sequence[str], size: int) -> Iterator[List[str]]:
    step = max(1, size)
    for start in range(0, len(items), step):
        yield list(items[start : start + step])


def parse_cigar(cigar: str) -> List[Tuple[int, str]]:
    if cigar == "*":
        return []
    ops = [(int(length), op) for length, op in CIGAR_RE.findall(cigar)]
    if not ops:
        raise ValueError(f"Unsupported or empty CIGAR: {cigar}")
    return ops


def reference_end(pos: int, ops: Sequence[Tuple[int, str]]) -> int:
    ref_pos = pos
    for length, op in ops:
        if op in {"M", "D", "N", "=", "X"}:
            ref_pos += length
    return ref_pos - 1


def alignment_blocks(pos: int, ops: Sequence[Tuple[int, str]]) -> List[Tuple[int, int]]:
    blocks: List[Tuple[int, int]] = []
    ref_pos = pos
    block_start: Optional[int] = None
    block_end: Optional[int] = None

    for length, op in ops:
        if op in {"M", "D", "=", "X"}:
            if block_start is None:
                block_start = ref_pos
                block_end = ref_pos + length - 1
            else:
                block_end = ref_pos + length - 1
            ref_pos += length
            continue
        if op == "N":
            if block_start is not None and block_end is not None:
                blocks.append((block_start, block_end))
            block_start = None
            block_end = None
            ref_pos += length
            continue
        if op in {"I", "S", "H", "P"}:
            continue
    if block_start is not None and block_end is not None:
        blocks.append((block_start, block_end))
    return blocks


def record_strand(flag: int) -> str:
    return "-" if (flag & 0x10) else "+"


def parse_sam_fields(line: str) -> Tuple[str, int, str, int, str, str]:
    fields = line.rstrip("\n").split("\t")
    if len(fields) < 11:
        raise ValueError(f"Malformed SAM record: {line.rstrip()}")
    return fields[0], int(fields[1]), fields[2], int(fields[3]), fields[5], fields[9]


def variant_supported_by_alignment(variant: Variant, pos: int, ops: Sequence[Tuple[int, str]], seq: str) -> bool:
    if not ops:
        return False
    seq_upper = seq.upper()

    if variant.kind == "substitution":
        ref_cursor = pos
        query_cursor = 0
        target_end = variant.pos + len(variant.ref) - 1
        for length, op in ops:
            if op in {"M", "=", "X"}:
                block_start = ref_cursor
                block_end = ref_cursor + length - 1
                if variant.pos >= block_start and target_end <= block_end:
                    offset = variant.pos - block_start
                    query_start = query_cursor + offset
                    query_end = query_start + len(variant.alt)
                    if query_end > len(seq_upper):
                        return False
                    return seq_upper[query_start:query_end] == variant.alt
                ref_cursor += length
                query_cursor += length
                continue
            if op in {"I", "S"}:
                query_cursor += length
                continue
            if op in {"D", "N"}:
                ref_cursor += length
                continue
            if op in {"H", "P"}:
                continue
        return False
    if variant.kind == "insertion":
        ref_cursor = pos
        query_cursor = 0
        anchor_end = variant.pos + variant.anchor_len - 1
        for length, op in ops:
            if op in {"M", "=", "X"}:
                ref_cursor += length
                query_cursor += length
                continue
            if op == "I":
                if (ref_cursor - 1) == anchor_end and length == len(variant.event_seq):
                    return seq_upper[query_cursor : query_cursor + length] == variant.event_seq
                query_cursor += length
                continue
            if op in {"D", "N"}:
                ref_cursor += length
                continue
            if op in {"S", "H", "P"}:
                if op == "S":
                    query_cursor += length
                continue
        return False
    if variant.kind == "deletion":
        ref_cursor = pos
        query_cursor = 0
        anchor_end = variant.pos + variant.anchor_len - 1
        deleted_len = len(variant.event_seq)
        for length, op in ops:
            if op in {"M", "=", "X"}:
                ref_cursor += length
                query_cursor += length
                continue
            if op == "D":
                if ref_cursor == (anchor_end + 1) and length == deleted_len:
                    return True
                ref_cursor += length
                continue
            if op == "N":
                ref_cursor += length
                continue
            if op in {"I", "S"}:
                query_cursor += length
                continue
            if op in {"H", "P"}:
                continue
        return False
    return False


def build_variant_position_index(
    variants: Sequence[Variant],
) -> Tuple[Dict[str, List[int]], Dict[Tuple[str, int], List[Variant]]]:
    positions_by_chrom: Dict[str, List[int]] = defaultdict(list)
    variants_by_locus: Dict[Tuple[str, int], List[Variant]] = defaultdict(list)
    seen_positions: Dict[Tuple[str, int], bool] = {}

    for variant in variants:
        if variant.bam_chrom is None:
            continue
        key = (variant.bam_chrom, variant.pos)
        variants_by_locus[key].append(variant)
        if key not in seen_positions:
            positions_by_chrom[variant.bam_chrom].append(variant.pos)
            seen_positions[key] = True
    for chrom in positions_by_chrom:
        positions_by_chrom[chrom].sort()
    return positions_by_chrom, variants_by_locus


def find_supporting_qnames(
    *,
    samtools: str,
    bam: Path,
    threads: int,
    variants: Sequence[Variant],
    region_batch_size: int,
) -> Dict[str, set[str]]:
    positions_by_chrom, variants_by_locus = build_variant_position_index(variants)
    variant_to_qnames: Dict[str, set[str]] = {variant.raw: set() for variant in variants}

    region_tokens: List[str] = []
    for chrom in sorted(positions_by_chrom):
        for pos in positions_by_chrom[chrom]:
            region_tokens.append(f"{chrom}:{pos}-{pos}")
    if not region_tokens:
        return variant_to_qnames
    log(f"[INFO] knowVAR: scanning {len(region_tokens)} loci from BAM for variant-supporting QNAMEs")

    for batch in chunked(region_tokens, region_batch_size):
        cmd = [samtools, "view", "-@", str(max(1, threads)), str(bam), *batch]
        for line in run_command_lines(cmd):
            qname, flag, chrom, pos, cigar, seq = parse_sam_fields(line)
            if chrom == "*" or cigar == "*" or seq == "*":
                continue
            ops = parse_cigar(cigar)
            end = reference_end(pos, ops)
            chrom_positions = positions_by_chrom.get(chrom)
            if not chrom_positions:
                continue
            start_idx = bisect.bisect_left(chrom_positions, pos)
            idx = start_idx
            while idx < len(chrom_positions) and chrom_positions[idx] <= end:
                locus_pos = chrom_positions[idx]
                for variant in variants_by_locus.get((chrom, locus_pos), ()):
                    if variant_supported_by_alignment(variant, pos, ops, seq):
                        variant_to_qnames[variant.raw].add(qname)
                idx += 1
    return variant_to_qnames


def query_gene_bins(
    gene_bins: Dict[str, Dict[int, List[GeneInterval]]],
    bin_size: int,
    chrom: str,
    blocks: Sequence[Tuple[int, int]],
    strand: str,
) -> Tuple[set[str], set[str]]:
    chrom_bins = gene_bins.get(chrom)
    if not chrom_bins:
        return set(), set()
    unstranded: set[str] = set()
    stranded: set[str] = set()
    seen_intervals: set[GeneInterval] = set()

    for block_start, block_end in blocks:
        start_bin = (block_start - 1) // bin_size
        end_bin = (block_end - 1) // bin_size
        for bin_id in range(start_bin, end_bin + 1):
            for interval in chrom_bins.get(bin_id, ()):
                if interval in seen_intervals:
                    continue
                if interval.end < block_start or interval.start > block_end:
                    continue
                seen_intervals.add(interval)
                unstranded.add(interval.gene)
                if interval.strand not in {"+", "-"} or interval.strand == strand:
                    stranded.add(interval.gene)
    return stranded, unstranded


def collect_qname_gene_sets(
    *,
    samtools: str,
    bam: Path,
    threads: int,
    qnames: set[str],
    gene_bins: Dict[str, Dict[int, List[GeneInterval]]],
    bin_size: int,
) -> Tuple[Dict[str, set[str]], Dict[str, set[str]]]:
    qname_to_stranded_genes: Dict[str, set[str]] = defaultdict(set)
    qname_to_unstranded_genes: Dict[str, set[str]] = defaultdict(set)

    if not qnames:
        return qname_to_stranded_genes, qname_to_unstranded_genes
    log(f"[INFO] knowVAR: rescanning BAM to collect gene overlaps for {len(qnames)} read names")
    cmd = [samtools, "view", "-@", str(max(1, threads)), str(bam)]
    for line in run_command_lines(cmd):
        qname, flag, chrom, pos, cigar, _seq = parse_sam_fields(line)
        if qname not in qnames:
            continue
        if chrom == "*" or cigar == "*":
            continue
        ops = parse_cigar(cigar)
        blocks = alignment_blocks(pos, ops)
        if not blocks:
            continue
        strand = record_strand(flag)
        stranded, unstranded = query_gene_bins(
            gene_bins,
            bin_size,
            canonical_chrom(chrom),
            blocks,
            strand,
        )
        if stranded:
            qname_to_stranded_genes[qname].update(stranded)
        if unstranded:
            qname_to_unstranded_genes[qname].update(unstranded)
    return qname_to_stranded_genes, qname_to_unstranded_genes


def aggregate_variant_gene_weights(
    variants: Sequence[Variant],
    variant_to_qnames: Dict[str, set[str]],
    qname_to_genes: Dict[str, set[str]],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for variant in variants:
        gene_weights: Dict[str, float] = defaultdict(float)
        for qname in variant_to_qnames.get(variant.raw, ()):
            genes = qname_to_genes.get(qname)
            if not genes:
                continue
            weight = 1.0 / float(len(genes))
            for gene in genes:
                gene_weights[gene] += weight
        out[variant.raw] = dict(gene_weights)
    return out


def format_weight(value: float) -> str:
    text = f"{value:.6f}"
    text = text.rstrip("0").rstrip(".")
    return text or "0"


def write_flat_output(path: Path, variants: Sequence[Variant], weights_by_variant: Dict[str, Dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for variant in variants:
            items = [variant.raw]
            gene_weights = weights_by_variant.get(variant.raw, {})
            for gene, weight in sorted(gene_weights.items(), key=lambda item: (-item[1], item[0])):
                items.extend([gene, format_weight(weight)])
            handle.write("\t".join(items) + "\n")


def main() -> int:
    args = parse_args()

    variant_list_path = Path(args.variant_list).resolve()
    bam_path = Path(args.bam).resolve()
    gtf_path = Path(args.gtf).resolve()
    if args.output_prefix is None:
        output_prefix = variant_list_path.with_name(variant_list_path.name + ".knowVAR")
    else:
        output_prefix = Path(args.output_prefix).resolve()
    variants = load_variants(variant_list_path)
    complex_count = sum(1 for variant in variants if variant.kind == "complex")
    if complex_count > 0:
        log(
            "[WARN] knowVAR: "
            f"{complex_count} complex variants do not follow simple substitution/insertion/deletion rules "
            "and will be skipped during support detection"
        )
    bam_contigs = load_bam_header_contigs(args.samtools, bam_path, args.threads)
    variants = attach_bam_chroms(variants, bam_contigs)
    gene_bins = load_gtf_gene_bins(gtf_path, args.gtf_bin_size)

    variant_to_qnames = find_supporting_qnames(
        samtools=args.samtools,
        bam=bam_path,
        threads=args.threads,
        variants=variants,
        region_batch_size=args.region_batch_size,
    )
    all_qnames: set[str] = set()
    for qnames in variant_to_qnames.values():
        all_qnames.update(qnames)
    qname_to_stranded_genes, qname_to_unstranded_genes = collect_qname_gene_sets(
        samtools=args.samtools,
        bam=bam_path,
        threads=args.threads,
        qnames=all_qnames,
        gene_bins=gene_bins,
        bin_size=args.gtf_bin_size,
    )

    stranded_weights = aggregate_variant_gene_weights(variants, variant_to_qnames, qname_to_stranded_genes)
    unstranded_weights = aggregate_variant_gene_weights(variants, variant_to_qnames, qname_to_unstranded_genes)

    stranded_path = Path(f"{output_prefix}.stranded.tsv")
    unstranded_path = Path(f"{output_prefix}.unstranded.tsv")
    write_flat_output(stranded_path, variants, stranded_weights)
    write_flat_output(unstranded_path, variants, unstranded_weights)

    support_count = sum(len(qnames) for qnames in variant_to_qnames.values())
    log(
        "[INFO] knowVAR: "
        f"variants={len(variants)}, variant_qname_links={support_count}, unique_qnames={len(all_qnames)}"
    )
    log(f"[INFO] knowVAR: wrote stranded output   -> {stranded_path}")
    log(f"[INFO] knowVAR: wrote unstranded output -> {unstranded_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
