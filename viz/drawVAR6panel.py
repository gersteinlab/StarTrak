#!/usr/bin/env python3
from __future__ import annotations

"""
drawVAR6panel.py

Draw per-variant 3-panel or 6-panel figures from a variation matrix.

Inputs
------
1. Variant input:
   - a text file with one variant per line
   - or an inline comma-separated list such as:
       1:100:A:T,3:100:A:T,2:100:A:T,4:100:A:T
2. One or both of:
   - Variation matrix TSV(.gz)
   - BAM + reference FASTA (temporary matrix is built via samtools mpileup)
3. Optional spot_meta.tsv
4. Optional pathology image

Panels
------
- Without overlay inputs: 3 panels
  AF (spatial), Mut count (spatial), WT count (spatial)
- With both spot_meta and pathology image: 6 panels
  top row   = spatial AF / Mut / WT
  bottom row= overlay AF / Mut / WT

Examples
--------
python3 drawVAR6panel.py --variant-input '1:100:A:T,3:100:A:T' --variation-matrix RNA_var_mat.txt.gz
python3 drawVAR6panel.py --variant-input variants.txt --variation-matrix RNA_var_mat.txt.gz --spot-meta-tsv spot_meta.tsv --patho-img patho.png
python3 drawVAR6panel.py --variant-input variants.txt --bam sample.bam --ref-fasta ref.fa --spot-meta-tsv spot_meta.tsv
python3 drawVAR6panel.py --variant-input variants.txt --variation-matrix RNA_var_mat.txt.gz --bam sample.bam --ref-fasta ref.fa --spot-meta-tsv spot_meta.tsv
"""

import argparse
import gzip
import math
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


REPO_ROOT = _repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from libexec.utils import detect_pixel_start, norm_pixel_name, open_text_maybe_gzip
from spVarpy.utils import load_rgb_image, spot_meta_coords_to_image_frame


PIXEL_RE = re.compile(r"^(-?\d+)[_x](-?\d+)$")
CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=(
            "Draw 3-panel or 6-panel variant figures from a variation matrix. "
            "The matrix can be provided directly, or derived on the fly from BAM "
            "with samtools mpileup for the requested variants. "
            "With spot_meta + pathology image, each variant gets a 6-panel figure "
            "(spatial AF/mut/WT plus overlay AF/mut/WT). "
            "Without overlay inputs, only the top 3 spatial panels are drawn."
        ),
        epilog=(
            "Variant input:\n"
            "  1) file: one variant per line\n"
            "  2) inline list: 1:100:A:T,3:100:A:T,2:100:A:T\n"
            "\n"
            "Matrix source (use one or both):\n"
            "  --variation-matrix RNA_var_mat.txt.gz\n"
            "  --bam sample.bam --ref-fasta ref.fa [--pixelloc pixels.txt | --spot-meta-tsv spot_meta.tsv]\n"
            "  when both are provided, variants missing from --variation-matrix are retried from BAM\n"
            "\n"
            "Examples:\n"
            "  python3 drawVAR6panel.py --variant-input '1:100:A:T,3:100:A:T' \\\n"
            "    --variation-matrix RNA_var_mat.txt.gz\n"
            "  python3 drawVAR6panel.py --variant-input variants.txt \\\n"
            "    --variation-matrix RNA_var_mat.txt.gz \\\n"
            "    --spot-meta-tsv spot_meta.tsv --patho-img pathology.png\n"
            "  python3 drawVAR6panel.py --variant-input variants.txt \\\n"
            "    --bam sample.bam --ref-fasta ref.fa \\\n"
            "    --spot-meta-tsv spot_meta.tsv --patho-img pathology.png\n"
            "  python3 drawVAR6panel.py --variant-input variants.txt \\\n"
            "    --variation-matrix RNA_var_mat.txt.gz \\\n"
            "    --bam sample.bam --ref-fasta ref.fa \\\n"
            "    --spot-meta-tsv spot_meta.tsv --patho-img pathology.png\n"
            "  python3 drawVAR6panel.py --result-dir result \\\n"
            "    --variant-input variants.txt --patho-img pathology.png\n"
            "\n"
            "Outputs:\n"
            "  One PNG per variant, for example:\n"
            "    rank001_1_100_A_T.png\n"
            "    rank002_3_100_A_T.png\n"
            "\n"
            "Default output directory:\n"
            "  matrix mode: <variation-matrix-dir>/figure/var6panel\n"
            "  BAM mode:    <bam-dir>/figure/var6panel"
        ),
    )
    parser.add_argument(
        "--variant-input",
        required=True,
        help=(
            "Variant input as a file (one variant per line) or an inline comma-separated list "
            "such as 1:100:A:T,3:100:A:T"
        ),
    )
    parser.add_argument(
        "--result-dir",
        "--result-folder",
        dest="result_dir",
        default=None,
        help=(
            "Convenience mode: starTrak output root or result directory. "
            "Missing --variation-matrix, --bam, and --spot-meta-tsv are auto-resolved from here when possible."
        ),
    )
    parser.add_argument(
        "--variation-matrix",
        default=None,
        help="Variation matrix TSV(.gz) with variant rows and spot columns",
    )
    parser.add_argument(
        "--bam",
        default=None,
        help="Optional BAM used to count requested variants not found in --variation-matrix, or all requested variants when --variation-matrix is omitted",
    )
    parser.add_argument(
        "--ref-fasta",
        default=None,
        help="Reference FASTA required with --bam",
    )
    parser.add_argument(
        "--pixelloc",
        default=None,
        help="Optional file with one pixel/spot per line for BAM mode. If omitted, drawVAR6panel.py derives it from --spot-meta-tsv",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Thread count passed to samtools in BAM mode",
    )
    parser.add_argument(
        "--bam2mat-awk",
        default=None,
        help="Compatibility option used to infer BAM read-name spot parsing mode (for example RNA or 10x)",
    )
    parser.add_argument("--spot-meta-tsv", default=None, help="Optional spot_meta.tsv with spot/pixel coordinates")
    parser.add_argument("--patho-img", default=None, help="Optional pathology image for overlay panels")
    parser.add_argument(
        "-o",
        "--out-dir",
        default=None,
        help="Output directory. Defaults to <variation-matrix-dir>/figure/var6panel when --variation-matrix is provided, otherwise <bam-dir>/figure/var6panel",
    )
    parser.add_argument(
        "--output-obj",
        nargs="?",
        const="__AUTO__",
        default=None,
        help=(
            "Optional pickle(.pkl/.pkl.gz) path for a plot-ready Python object. "
            "If passed without a value, writes <out-dir>/var6panel_payload.pkl.gz"
        ),
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG DPI")
    parser.add_argument("--rank-start", type=int, default=1, help="Starting display rank for output figure titles and filenames")
    parser.add_argument(
        "--af-enhanced",
        action="store_true",
        help=(
            "Opt in to positive-AF-only coloring, square-root AF color scaling, "
            "and AF-dependent point sizes. The default preserves the original "
            "drawVAR6panel AF display."
        ),
    )
    parser.add_argument(
        "--af-enhanced-variants",
        default=None,
        help=(
            "Comma-separated variants that opt in to enhanced AF display. "
            "Other variants in the same run retain the original AF display."
        ),
    )
    parser.add_argument(
        "--display-ranks",
        default=None,
        help=(
            "Optional comma-separated display ranks corresponding one-to-one "
            "with --variant-input (for example 1,2,3,3)."
        ),
    )
    args = parser.parse_args()
    if args.result_dir is None and args.variation_matrix is None and args.bam is None:
        parser.error("at least one of --variation-matrix or --bam is required unless --result-dir is provided")
    return args


def canonical_variant_key(key: str) -> str:
    text = str(key).strip()
    parts = text.split(":")
    if len(parts) < 4:
        return text
    chrom = canonical_chrom_name(parts[0])
    return f"{chrom}:{parts[1]}:{parts[2]}:{parts[3]}"


def safe_file_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_") or "variant"


def load_variant_lines_from_spec(spec: str) -> Tuple[List[str], Optional[Path]]:
    path = Path(spec).expanduser()
    try:
        path_exists = path.exists()
    except OSError:
        path_exists = False
    if path_exists:
        resolved = path.resolve()
        values: List[str] = []
        with open_text_maybe_gzip(str(resolved)) as handle:
            for raw_line in handle:
                line = str(raw_line).strip()
                if not line or line.startswith("#"):
                    continue
                values.append(line)
        if not values:
            raise ValueError(f"No variants loaded from {resolved}")
        return values, resolved
    values = [item.strip() for item in str(spec).split(",") if item.strip()]
    if not values:
        raise ValueError("Inline variant list is empty")
    return values, None


def unique_preserve_order(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for value in values:
        key = canonical_variant_key(str(value))
        if key in seen:
            continue
        seen.add(key)
        out.append(str(value).strip())
    return out


def parse_variant_fields(value: str) -> Tuple[str, str, str, str]:
    text = str(value).strip()
    parts = text.split(":")
    if len(parts) != 4:
        raise ValueError(f"Invalid variant format: {value}")
    chrom, pos_text, ref, alt = parts
    pos = int(pos_text)
    if pos <= 0:
        raise ValueError(f"Variant position must be positive: {value}")
    return chrom, str(pos), ref, alt


def detect_output_layout(base: Path) -> tuple[Path, Path]:
    base = base.expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Result directory not found: {base}")
    if base.name == "result":
        return base.parent.resolve(), base
    if (base / "result").is_dir():
        return base, (base / "result").resolve()
    return base.parent.resolve(), base


def _candidate_result_roots(output_root: Path, result_dir: Path) -> List[Path]:
    return unique_existing_paths([result_dir, output_root, output_root / "result"])


def guess_sample_prefix(output_root: Path, result_dir: Path) -> Optional[str]:
    for root in _candidate_result_roots(output_root, result_dir):
        hits: List[Path] = []
        for pattern in ("*_RNA_var_mat.txt.gz", "*_RNA_var_mat.txt"):
            hits.extend(
                path
                for path in sorted(root.glob(pattern))
                if "embedregion" not in path.name and "_MM_" not in path.name
            )
        if len(hits) == 1:
            name = hits[0].name
            for suffix in ("_RNA_var_mat.txt.gz", "_RNA_var_mat.txt"):
                if name.endswith(suffix):
                    return name[: -len(suffix)]
    return None


def first_existing_path(candidates: Sequence[Path]) -> Optional[Path]:
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate.resolve()
    return None


def unique_existing_paths(paths: Iterable[Path]) -> List[Path]:
    out: List[Path] = []
    seen: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        resolved = path.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        out.append(resolved)
    return out


def resolve_result_variation_matrix(
    *,
    explicit: Optional[str],
    output_root: Path,
    result_dir: Path,
    sample_prefix: Optional[str],
) -> Optional[Path]:
    if explicit:
        return Path(explicit).expanduser().resolve()
    candidates: List[Path] = []
    for root in _candidate_result_roots(output_root, result_dir):
        if sample_prefix:
            candidates.extend(
                [
                    root / f"{sample_prefix}_RNA_var_mat.txt.gz",
                    root / f"{sample_prefix}_RNA_var_mat.txt",
                ]
            )
    resolved = first_existing_path(candidates)
    if resolved is not None:
        return resolved
    glob_hits: List[Path] = []
    if sample_prefix is None:
        for root in _candidate_result_roots(output_root, result_dir):
            for pattern in ("*_RNA_var_mat.txt.gz", "*_RNA_var_mat.txt"):
                glob_hits.extend(
                    path
                    for path in sorted(root.glob(pattern))
                    if "embedregion" not in path.name and "_MM_" not in path.name
                )
    glob_hits = unique_existing_paths(glob_hits)
    if len(glob_hits) == 1:
        return glob_hits[0]
    return None


def resolve_result_spot_meta(
    *,
    explicit: Optional[str],
    output_root: Path,
    result_dir: Path,
    sample_prefix: Optional[str],
) -> Optional[Path]:
    if explicit:
        return Path(explicit).expanduser().resolve()
    candidates: List[Path] = []
    for root in _candidate_result_roots(output_root, result_dir):
        candidates.extend(
            [
                root / "spot_meta.tsv",
                root / "spot_meta.tsv.gz",
            ]
        )
        if sample_prefix:
            candidates.extend(
                [
                    root / f"{sample_prefix}_spots_used.tsv",
                    root / f"{sample_prefix}_spots_used.tsv.gz",
                    root / f"{sample_prefix}_embedregion_predict_spot_meta.tsv",
                    root / f"{sample_prefix}_embedregion_predict_spot_meta.tsv.gz",
                    root / f"{sample_prefix}_embedregion_embed_spot_meta.tsv",
                    root / f"{sample_prefix}_embedregion_embed_spot_meta.tsv.gz",
                ]
            )
    resolved = first_existing_path(candidates)
    if resolved is not None:
        return resolved
    glob_hits: List[Path] = []
    for root in _candidate_result_roots(output_root, result_dir):
        glob_hits.extend(sorted(root.glob("*spots_used.tsv")))
        glob_hits.extend(sorted(root.glob("*spots_used.tsv.gz")))
        glob_hits.extend(sorted(root.glob("*spot_meta*.tsv")))
        glob_hits.extend(sorted(root.glob("*spot_meta*.tsv.gz")))
    glob_hits = unique_existing_paths(glob_hits)
    if len(glob_hits) == 1:
        return glob_hits[0]
    return None


def resolve_result_bam(
    *,
    explicit: Optional[str],
    output_root: Path,
    result_dir: Path,
    sample_prefix: Optional[str],
) -> Optional[Path]:
    if explicit:
        return Path(explicit).expanduser().resolve()
    candidates: List[Path] = []
    for root in _candidate_result_roots(output_root, result_dir):
        if sample_prefix:
            candidates.extend(
                [
                    root / f"{sample_prefix}.curated.bam",
                    root / f"{sample_prefix}.bam",
                    root / f"{sample_prefix}_MM.bam",
                ]
            )
    resolved = first_existing_path(candidates)
    if resolved is not None:
        return resolved
    glob_hits: List[Path] = []
    for root in _candidate_result_roots(output_root, result_dir):
        glob_hits.extend(sorted(root.glob("*.curated.bam")))
        glob_hits.extend(sorted(root.glob("*.bam")))
    glob_hits = unique_existing_paths(glob_hits)
    if len(glob_hits) == 1:
        return glob_hits[0]
    return None


def parse_variant_kind(ref: str, alt: str) -> str:
    ref_upper = ref.upper()
    alt_upper = alt.upper()
    if len(ref_upper) == len(alt_upper):
        return "substitution"
    if len(alt_upper) > len(ref_upper) and alt_upper.startswith(ref_upper):
        return "insertion"
    if len(ref_upper) > len(alt_upper) and ref_upper.startswith(alt_upper):
        return "deletion"
    return "complex"


def variant_requires_direct_bam_scan(value: str) -> bool:
    _chrom, _pos, ref, alt = parse_variant_fields(value)
    return parse_variant_kind(ref, alt) == "substitution" and len(ref) > 1


def canonical_chrom_name(name: str) -> str:
    text = str(name).strip()
    if text.lower().startswith("chr"):
        text = text[3:]
    upper = text.upper()
    if upper in {"M", "MT", "CHRM", "CHRMT"}:
        return "MT"
    return upper


def load_bam_header_contigs(bam_path: Path, threads: int) -> List[str]:
    cmd = ["samtools", "view", "-H", "-@", str(max(1, int(threads))), str(bam_path)]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError as exc:
        raise RuntimeError("samtools was not found in PATH") from exc
    contigs: List[str] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("@SQ\t"):
            continue
        for field in line.split("\t")[1:]:
            if field.startswith("SN:"):
                contigs.append(field[3:])
                break
    return contigs


def resolve_bam_chrom_name(raw_chrom: str, bam_contigs: Sequence[str]) -> Optional[str]:
    target = canonical_chrom_name(raw_chrom)
    matches = [contig for contig in bam_contigs if canonical_chrom_name(contig) == target]
    if not matches:
        return None
    for candidate in matches:
        if candidate == raw_chrom:
            return candidate
    return matches[0]


def load_spot_names_from_pixelloc(pixelloc_path: Path) -> List[str]:
    values: List[str] = []
    seen: set[str] = set()
    with open_text_maybe_gzip(str(pixelloc_path)) as handle:
        for raw_line in handle:
            value = norm_pixel_name(str(raw_line).strip())
            if value == "" or value in seen:
                continue
            seen.add(value)
            values.append(value)
    if not values:
        raise ValueError(f"No usable pixel/spot entries found in {pixelloc_path}")
    return values


def load_spot_names_from_spot_meta(spot_meta_tsv: Path) -> List[str]:
    meta_df = pd.read_csv(spot_meta_tsv, sep="\t", low_memory=False)
    key_col = "spot" if "spot" in meta_df.columns else ("pixel" if "pixel" in meta_df.columns else None)
    if key_col is None:
        raise ValueError("spot_meta.tsv must contain a 'spot' or 'pixel' column")
    values: List[str] = []
    seen: set[str] = set()
    for raw_value in meta_df[key_col].tolist():
        value = norm_pixel_name(str(raw_value).strip())
        if value == "" or value in seen:
            continue
        seen.add(value)
        values.append(value)
    if not values:
        raise ValueError(f"No usable pixel/spot entries found in {spot_meta_tsv}")
    return values


def infer_bam_qname_mode(bam2mat_awk: Optional[str]) -> str:
    if bam2mat_awk is None or str(bam2mat_awk).strip() == "":
        return "rna"
    token = Path(str(bam2mat_awk).strip()).name.lower()
    if "10x" in token or "cellranger" in token:
        return "10x"
    return "rna"


def extract_spot_from_qname(qname: str, known_spots: set[str], bam2mat_awk: Optional[str]) -> Optional[str]:
    token = str(qname).strip()
    if token.endswith("/1") or token.endswith("/2"):
        token = token[:-2]
    token = token.split(":", 1)[0]
    token_norm = norm_pixel_name(token)
    candidates: List[str] = [token_norm]
    if infer_bam_qname_mode(bam2mat_awk) == "rna":
        parts = token_norm.split("_")
        for idx in range(1, len(parts)):
            candidates.append("_".join(parts[idx:]))
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate in known_spots:
            return candidate
    return None


def parse_cigar_ops(cigar: str) -> List[Tuple[int, str]]:
    return [(int(length), op) for length, op in CIGAR_RE.findall(str(cigar))]


def reference_end(pos: int, ops: Sequence[Tuple[int, str]]) -> int:
    ref_span = 0
    for length, op in ops:
        if op in {"M", "D", "N", "=", "X"}:
            ref_span += int(length)
    return int(pos) + ref_span - 1 if ref_span > 0 else int(pos) - 1


def parse_sam_fields(line: str) -> Tuple[str, str, int, str, str]:
    fields = str(line).rstrip("\n").split("\t")
    if len(fields) < 11:
        raise ValueError(f"Malformed SAM record: {line.rstrip()}")
    return fields[0], fields[2], int(fields[3]), fields[5], fields[9]


def extract_alignment_subsequence(
    *,
    variant_pos: int,
    variant_ref_len: int,
    read_pos: int,
    ops: Sequence[Tuple[int, str]],
    seq: str,
) -> Optional[str]:
    ref_cursor = int(read_pos)
    query_cursor = 0
    target_end = int(variant_pos) + int(variant_ref_len) - 1
    seq_upper = str(seq).upper()
    for length, op in ops:
        if op in {"M", "=", "X"}:
            block_start = ref_cursor
            block_end = ref_cursor + int(length) - 1
            if variant_pos >= block_start and target_end <= block_end:
                offset = variant_pos - block_start
                query_start = query_cursor + offset
                query_end = query_start + int(variant_ref_len)
                if query_end > len(seq_upper):
                    return None
                return seq_upper[query_start:query_end]
            ref_cursor += int(length)
            query_cursor += int(length)
            continue
        if op in {"I", "S"}:
            query_cursor += int(length)
            continue
        if op in {"D", "N"}:
            ref_cursor += int(length)
            continue
        if op in {"H", "P"}:
            continue
    return None


def build_direct_payload_map_from_bam(
    *,
    bam_path: Path,
    variant_values: Sequence[str],
    spot_names: Sequence[str],
    threads: int,
    bam2mat_awk: Optional[str],
) -> Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    n_spots = len(spot_names)
    if n_spots == 0:
        raise ValueError("No spot names are available for direct BAM scanning")
    known_spots = {norm_pixel_name(name) for name in spot_names}
    spot_to_idx = {norm_pixel_name(name): idx for idx, name in enumerate(spot_names)}
    bam_contigs = load_bam_header_contigs(bam_path, threads)

    variants: List[Dict[str, object]] = []
    for value in unique_preserve_order(variant_values):
        chrom, pos_text, ref, alt = parse_variant_fields(value)
        bam_chrom = resolve_bam_chrom_name(chrom, bam_contigs)
        if bam_chrom is None:
            log(f"[WARN] drawVAR6panel: BAM contig not found for direct-scan variant {value}")
            continue
        variants.append(
            {
                "raw": str(value).strip(),
                "canonical": canonical_variant_key(value),
                "bam_chrom": bam_chrom,
                "pos": int(pos_text),
                "ref": ref.upper(),
                "alt": alt.upper(),
            }
        )
    if not variants:
        return {}
    ad_by_variant: Dict[str, np.ndarray] = {}
    dp_by_variant: Dict[str, np.ndarray] = {}
    variants_by_chrom: Dict[str, List[Dict[str, object]]] = {}
    region_tokens: List[str] = []
    seen_regions: set[str] = set()
    for variant in variants:
        ad_by_variant[str(variant["canonical"])] = np.zeros((n_spots,), dtype=np.float32)
        dp_by_variant[str(variant["canonical"])] = np.zeros((n_spots,), dtype=np.float32)
        chrom = str(variant["bam_chrom"])
        variants_by_chrom.setdefault(chrom, []).append(variant)
        region_token = f"{chrom}:{int(variant['pos'])}-{int(variant['pos']) + len(str(variant['ref'])) - 1}"
        if region_token not in seen_regions:
            seen_regions.add(region_token)
            region_tokens.append(region_token)
    log(
        "[INFO] drawVAR6panel: "
        f"direct BAM scan for {len(variants)} multi-base substitution variants"
    )

    batch_size = 200
    for batch_start in range(0, len(region_tokens), batch_size):
        batch = region_tokens[batch_start : batch_start + batch_size]
        cmd = ["samtools", "view", "-@", str(max(1, int(threads))), str(bam_path), *batch]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError as exc:
            raise RuntimeError("samtools was not found in PATH") from exc
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                qname, chrom, read_pos, cigar, seq = parse_sam_fields(line)
                if chrom == "*" or cigar == "*" or seq == "*":
                    continue
                spot_name = extract_spot_from_qname(qname, known_spots, bam2mat_awk)
                if spot_name is None:
                    continue
                spot_idx = spot_to_idx.get(spot_name)
                if spot_idx is None:
                    continue
                ops = parse_cigar_ops(cigar)
                read_end = reference_end(read_pos, ops)
                if read_end < read_pos:
                    continue
                for variant in variants_by_chrom.get(chrom, ()):
                    variant_pos = int(variant["pos"])
                    variant_ref = str(variant["ref"])
                    if variant_pos < read_pos or (variant_pos + len(variant_ref) - 1) > read_end:
                        continue
                    observed_seq = extract_alignment_subsequence(
                        variant_pos=variant_pos,
                        variant_ref_len=len(variant_ref),
                        read_pos=read_pos,
                        ops=ops,
                        seq=seq,
                    )
                    if observed_seq is None:
                        continue
                    canonical_key = str(variant["canonical"])
                    dp_by_variant[canonical_key][spot_idx] += 1.0
                    if observed_seq == str(variant["alt"]):
                        ad_by_variant[canonical_key][spot_idx] += 1.0
        finally:
            stdout = proc.stdout
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
            if stdout is not None:
                stdout.close()
            return_code = proc.wait()
            if return_code != 0:
                raise RuntimeError(stderr_text.strip() or f"samtools view failed for {bam_path}")
    payload_map: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
    for variant in variants:
        canonical_key = str(variant["canonical"])
        ad_row = ad_by_variant[canonical_key]
        dp_row = dp_by_variant[canonical_key]
        if not np.any(dp_row > 0.0):
            continue
        vaf_row = np.full(ad_row.shape, np.nan, dtype=np.float32)
        np.divide(ad_row, dp_row, out=vaf_row, where=dp_row > 0.0)
        payload_map[canonical_key] = (
            str(variant["raw"]),
            ad_row.astype(np.float32, copy=False),
            dp_row.astype(np.float32, copy=False),
            vaf_row.astype(np.float32, copy=False),
        )
    return payload_map


def build_temp_loci_file(variants: Sequence[Dict[str, object]], temp_dir: Path) -> Path:
    out_path = temp_dir / "variant_loci.tsv"
    lines: List[str] = []
    seen: set[Tuple[str, str]] = set()
    for variant in variants:
        chrom = str(variant["bam_chrom"])
        pos = str(variant["pos"])
        key = (chrom, pos)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{chrom}\t{pos}\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def iter_mpileup_observations(
    bases: str,
    qnames: str,
    ref_base: str,
    raw_line: str,
) -> Iterable[Tuple[Optional[str], Optional[str], Optional[str], str]]:
    qname_values = qnames.split(",") if qnames else []
    qname_idx = 0
    i = 0
    ref_upper = str(ref_base).upper()
    while i < len(bases):
        token = bases[i]
        if token == "^":
            i += 2
            continue
        if token == "$":
            i += 1
            continue
        if token in "+-":
            i += 1
            num_start = i
            while i < len(bases) and bases[i].isdigit():
                i += 1
            if num_start == i:
                raise ValueError(f"Malformed mpileup indel token: {raw_line.rstrip()}")
            i += int(bases[num_start:i])
            continue
        if qname_idx >= len(qname_values):
            raise ValueError(f"mpileup bases and QNAME fields do not match: {raw_line.rstrip()}")
        qname = qname_values[qname_idx]
        qname_idx += 1

        if token in ".,":
            observed_base: Optional[str] = ref_upper
        elif token in "ACGTNacgtn":
            observed_base = token.upper()
        else:
            observed_base = None
        i += 1

        insertion_seq: Optional[str] = None
        deletion_seq: Optional[str] = None
        while i < len(bases) and bases[i] in "+-":
            sign = bases[i]
            i += 1
            num_start = i
            while i < len(bases) and bases[i].isdigit():
                i += 1
            if num_start == i:
                raise ValueError(f"Malformed mpileup indel token: {raw_line.rstrip()}")
            indel_len = int(bases[num_start:i])
            indel_seq = bases[i : i + indel_len].upper()
            if len(indel_seq) != indel_len:
                raise ValueError(f"Truncated mpileup indel token: {raw_line.rstrip()}")
            i += indel_len
            if sign == "+":
                insertion_seq = indel_seq
            else:
                deletion_seq = indel_seq
        yield observed_base, insertion_seq, deletion_seq, qname
    if qname_idx != len(qname_values):
        raise ValueError(f"mpileup bases and QNAME fields do not match: {raw_line.rstrip()}")


def classify_mpileup_observation(
    *,
    ref: str,
    alt: str,
    observed_base: Optional[str],
    insertion_seq: Optional[str],
    deletion_seq: Optional[str],
) -> Tuple[bool, bool]:
    ref_upper = ref.upper()
    alt_upper = alt.upper()
    if observed_base is None:
        return False, False
    kind = parse_variant_kind(ref_upper, alt_upper)
    if kind == "substitution" and len(ref_upper) == 1 and len(alt_upper) == 1:
        if observed_base == alt_upper:
            return True, True
        if observed_base == ref_upper:
            return True, False
        return False, False
    if kind == "insertion" and len(ref_upper) == 1:
        inserted = alt_upper[len(ref_upper) :]
        if observed_base != ref_upper:
            return False, False
        if insertion_seq == inserted:
            return True, True
        if insertion_seq is None:
            return True, False
        return False, False
    if kind == "deletion" and len(alt_upper) == 1 and ref_upper.startswith(alt_upper):
        deleted = ref_upper[len(alt_upper) :]
        if observed_base != alt_upper:
            return False, False
        if deletion_seq == deleted:
            return True, True
        if deletion_seq is None:
            return True, False
        return False, False
    return False, False


def build_mpileup_payload_map_from_bam(
    *,
    bam_path: Path,
    ref_fasta: Path,
    variant_values: Sequence[str],
    spot_names: Sequence[str],
    threads: int,
    bam2mat_awk: Optional[str],
    temp_dir: Path,
) -> Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    n_spots = len(spot_names)
    if n_spots == 0:
        raise ValueError("No spot names are available for BAM mpileup")
    known_spots = {norm_pixel_name(name) for name in spot_names}
    spot_to_idx = {norm_pixel_name(name): idx for idx, name in enumerate(spot_names)}
    bam_contigs = load_bam_header_contigs(bam_path, threads)

    variants: List[Dict[str, object]] = []
    for value in unique_preserve_order(variant_values):
        chrom, pos_text, ref, alt = parse_variant_fields(value)
        bam_chrom = resolve_bam_chrom_name(chrom, bam_contigs)
        if bam_chrom is None:
            log(f"[WARN] drawVAR6panel: BAM contig not found for mpileup variant {value}")
            continue
        variants.append(
            {
                "raw": str(value).strip(),
                "canonical": canonical_variant_key(value),
                "bam_chrom": bam_chrom,
                "pos": int(pos_text),
                "ref": ref.upper(),
                "alt": alt.upper(),
            }
        )
    if not variants:
        return {}
    loci_path = build_temp_loci_file(variants, temp_dir)
    variants_by_locus: Dict[Tuple[str, int], List[Dict[str, object]]] = {}
    ad_by_variant: Dict[str, np.ndarray] = {}
    dp_by_variant: Dict[str, np.ndarray] = {}
    for variant in variants:
        key = str(variant["canonical"])
        ad_by_variant[key] = np.zeros((n_spots,), dtype=np.float32)
        dp_by_variant[key] = np.zeros((n_spots,), dtype=np.float32)
        locus = (str(variant["bam_chrom"]), int(variant["pos"]))
        variants_by_locus.setdefault(locus, []).append(variant)
    cmd = [
        "samtools",
        "mpileup",
        "-A",
        "-B",
        "-d",
        "0",
        "-Q",
        "0",
        "--ff",
        "0",
        "-x",
        "-f",
        str(ref_fasta),
        "-l",
        str(loci_path),
        "--no-output-ends",
        "--output-QNAME",
        str(bam_path),
    ]
    log(
        "[INFO] drawVAR6panel: "
        f"running samtools mpileup for {len(variants)} requested variants"
    )
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError("samtools was not found in PATH") from exc
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 7:
                continue
            chrom = fields[0]
            try:
                pos = int(fields[1])
            except ValueError:
                continue
            locus_variants = variants_by_locus.get((chrom, pos))
            if not locus_variants:
                continue
            ref_base = fields[2]
            bases = fields[4]
            qnames = fields[6]
            for observed_base, insertion_seq, deletion_seq, qname in iter_mpileup_observations(
                bases,
                qnames,
                ref_base,
                line,
            ):
                spot_name = extract_spot_from_qname(qname, known_spots, bam2mat_awk)
                if spot_name is None:
                    continue
                spot_idx = spot_to_idx.get(spot_name)
                if spot_idx is None:
                    continue
                for variant in locus_variants:
                    counted, is_alt = classify_mpileup_observation(
                        ref=str(variant["ref"]),
                        alt=str(variant["alt"]),
                        observed_base=observed_base,
                        insertion_seq=insertion_seq,
                        deletion_seq=deletion_seq,
                    )
                    if not counted:
                        continue
                    canonical_key = str(variant["canonical"])
                    dp_by_variant[canonical_key][spot_idx] += 1.0
                    if is_alt:
                        ad_by_variant[canonical_key][spot_idx] += 1.0
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    finally:
        stdout = proc.stdout
        stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        if stdout is not None:
            stdout.close()
        return_code = proc.wait()
        if return_code != 0:
            raise RuntimeError(stderr_text.strip() or f"samtools mpileup failed for {bam_path}")
    payload_map: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
    for variant in variants:
        canonical_key = str(variant["canonical"])
        ad_row = ad_by_variant[canonical_key]
        dp_row = dp_by_variant[canonical_key]
        if not np.any(dp_row > 0.0):
            continue
        vaf_row = np.full(ad_row.shape, np.nan, dtype=np.float32)
        np.divide(ad_row, dp_row, out=vaf_row, where=dp_row > 0.0)
        payload_map[canonical_key] = (
            str(variant["raw"]),
            ad_row.astype(np.float32, copy=False),
            dp_row.astype(np.float32, copy=False),
            vaf_row.astype(np.float32, copy=False),
        )
    return payload_map


def parse_mn_token(token: str) -> Tuple[float, float]:
    text = str(token).strip()
    if text == "":
        return 0.0, 0.0
    alt_text, sep, depth_text = text.partition("/")
    if sep == "":
        return 0.0, 0.0
    try:
        alt = float(int(alt_text))
        depth = float(int(depth_text))
    except Exception:
        return 0.0, 0.0
    if alt < 0.0:
        alt = 0.0
    if depth < 0.0:
        depth = 0.0
    if alt > depth:
        alt = depth
    return alt, depth


def parse_dense_counts(rest: str, n_spots: int) -> Tuple[np.ndarray, np.ndarray]:
    ad = np.zeros((n_spots,), dtype=np.float32)
    dp = np.zeros((n_spots,), dtype=np.float32)
    if rest == "":
        return ad, dp
    fields = rest.split("\t")
    if len(fields) < n_spots:
        fields.extend([""] * (n_spots - len(fields)))
    for idx in range(n_spots):
        alt, depth = parse_mn_token(fields[idx])
        if depth <= 0.0:
            continue
        ad[idx] = float(alt)
        dp[idx] = float(depth)
    return ad, dp


def determine_variant_column(header: Sequence[str], pstart: int) -> int:
    header_lower = [str(x).strip().lower() for x in header]
    if "variation" in header_lower:
        return header_lower.index("variation")
    if "vcfvar" in header_lower:
        return header_lower.index("vcfvar")
    if pstart > 1:
        return 1
    return 0


def load_selected_variant_rows(
    matrix_path: Path,
    query_variants: Sequence[str],
    *,
    warn_missing: bool = True,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, np.ndarray, List[str]]:
    targets = unique_preserve_order(query_variants)
    pending = {canonical_variant_key(value) for value in targets}
    if not pending:
        raise ValueError("No variants requested")
    stream = open_text_maybe_gzip(str(matrix_path))
    close_fn = getattr(stream, "close", None)
    try:
        iterator = iter(stream)
        try:
            header_line = next(iterator)
        except StopIteration as exc:
            raise ValueError(f"Empty variation matrix: {matrix_path}") from exc
        header = str(header_line).rstrip("\n").split("\t")
        pstart = detect_pixel_start(header)
        if pstart >= len(header):
            raise ValueError(f"Variation matrix has no spot columns: {matrix_path}")
        spot_names = [norm_pixel_name(x) for x in header[pstart:]]
        variant_col = determine_variant_column(header, pstart)
        found: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}

        for line in iterator:
            text = str(line).rstrip("\n")
            if not text:
                continue
            parts = text.split("\t", pstart)
            if len(parts) < pstart:
                continue
            variant_raw = str(parts[variant_col]).strip() if variant_col < len(parts) else ""
            if variant_raw == "":
                continue
            variant_key = canonical_variant_key(variant_raw)
            if variant_key not in pending:
                continue
            rest = parts[pstart] if len(parts) > pstart else ""
            ad_row, dp_row = parse_dense_counts(rest, len(spot_names))
            vaf_row = np.full(ad_row.shape, np.nan, dtype=np.float32)
            np.divide(ad_row, dp_row, out=vaf_row, where=dp_row > 0.0)
            found[variant_key] = (variant_raw, ad_row, dp_row, vaf_row)
            pending.remove(variant_key)
            if not pending:
                break
    finally:
        if callable(close_fn):
            close_fn()
    ordered_variant_ids: List[str] = []
    ad_rows: List[np.ndarray] = []
    dp_rows: List[np.ndarray] = []
    vaf_rows: List[np.ndarray] = []
    missing: List[str] = []
    for query in targets:
        key = canonical_variant_key(query)
        payload = found.get(key)
        if payload is None:
            missing.append(query)
            continue
        variant_raw, ad_row, dp_row, vaf_row = payload
        ordered_variant_ids.append(str(variant_raw))
        ad_rows.append(ad_row.astype(np.float32, copy=False))
        dp_rows.append(dp_row.astype(np.float32, copy=False))
        vaf_rows.append(vaf_row.astype(np.float32, copy=False))
    if missing and warn_missing:
        log(f"[WARN] drawVAR6panel: {len(missing)} requested variants were not found. Examples: {missing[:5]}")
    if not ordered_variant_ids:
        return (
            spot_names,
            [],
            np.zeros((0, len(spot_names)), dtype=np.float32),
            np.zeros((0, len(spot_names)), dtype=np.float32),
            np.zeros((0, len(spot_names)), dtype=np.float32),
            missing,
        )
    ad = np.stack(ad_rows, axis=0).astype(np.float32)
    dp = np.stack(dp_rows, axis=0).astype(np.float32)
    vaf = np.stack(vaf_rows, axis=0).astype(np.float32)
    return spot_names, ordered_variant_ids, ad, dp, vaf, missing


def build_variant_payload_map(
    variant_ids: Sequence[str],
    ad: np.ndarray,
    dp: np.ndarray,
    vaf: np.ndarray,
) -> Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    out: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx, variant_id in enumerate(variant_ids):
        out[canonical_variant_key(variant_id)] = (
            str(variant_id),
            np.asarray(ad[idx], dtype=np.float32),
            np.asarray(dp[idx], dtype=np.float32),
            np.asarray(vaf[idx], dtype=np.float32),
        )
    return out


def assemble_selected_variant_rows(
    query_variants: Sequence[str],
    spot_names: Sequence[str],
    payload_map: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, List[str]]:
    ordered_variant_ids: List[str] = []
    ad_rows: List[np.ndarray] = []
    dp_rows: List[np.ndarray] = []
    vaf_rows: List[np.ndarray] = []
    missing: List[str] = []
    for query in unique_preserve_order(query_variants):
        payload = payload_map.get(canonical_variant_key(query))
        if payload is None:
            missing.append(query)
            continue
        variant_id, ad_row, dp_row, vaf_row = payload
        ordered_variant_ids.append(str(variant_id))
        ad_rows.append(np.asarray(ad_row, dtype=np.float32))
        dp_rows.append(np.asarray(dp_row, dtype=np.float32))
        vaf_rows.append(np.asarray(vaf_row, dtype=np.float32))
    if not ordered_variant_ids:
        n_spots = len(spot_names)
        return (
            [],
            np.zeros((0, n_spots), dtype=np.float32),
            np.zeros((0, n_spots), dtype=np.float32),
            np.zeros((0, n_spots), dtype=np.float32),
            missing,
        )
    return (
        ordered_variant_ids,
        np.stack(ad_rows, axis=0).astype(np.float32),
        np.stack(dp_rows, axis=0).astype(np.float32),
        np.stack(vaf_rows, axis=0).astype(np.float32),
        missing,
    )


def build_layout_frame(spot_names: Sequence[str], spot_meta_tsv: Optional[Path]) -> pd.DataFrame:
    out = pd.DataFrame({"spot": [norm_pixel_name(x) for x in spot_names]})
    out["matrix_idx"] = np.arange(int(out.shape[0]), dtype=np.int64)

    if spot_meta_tsv is not None:
        meta_df = pd.read_csv(spot_meta_tsv, sep="\t", low_memory=False)
        key_col = "spot" if "spot" in meta_df.columns else ("pixel" if "pixel" in meta_df.columns else None)
        if key_col is not None:
            meta = meta_df.copy()
            meta["_spot_norm"] = meta[key_col].astype(str).map(norm_pixel_name)
            meta = meta.drop_duplicates("_spot_norm", keep="first").set_index("_spot_norm")
            missing = [spot for spot in out["spot"].tolist() if spot not in meta.index]
            if missing:
                out = out.loc[out["spot"].isin(meta.index)].copy()
            aligned = meta.loc[out["spot"].tolist()].copy()
            if {"imageX", "imageY"}.issubset(aligned.columns):
                coord_x = pd.to_numeric(aligned["imageX"], errors="coerce").to_numpy(dtype=np.float64)
                coord_y = pd.to_numeric(aligned["imageY"], errors="coerce").to_numpy(dtype=np.float64)
                out["array_x"] = coord_x
                out["array_y"] = -coord_y
                out["overlay_x"] = coord_x
                out["overlay_y"] = coord_y
                return out
            if {"x_pixel", "y_pixel"}.issubset(aligned.columns):
                coord_x = pd.to_numeric(aligned["x_pixel"], errors="coerce").to_numpy(dtype=np.float64)
                coord_y = pd.to_numeric(aligned["y_pixel"], errors="coerce").to_numpy(dtype=np.float64)
                out["array_x"] = coord_x
                out["array_y"] = -coord_y
                out["overlay_x"] = coord_x
                out["overlay_y"] = coord_y
                return out
            if {"X", "Y"}.issubset(aligned.columns):
                coord_x = pd.to_numeric(aligned["X"], errors="coerce").to_numpy(dtype=np.float64)
                coord_y = pd.to_numeric(aligned["Y"], errors="coerce").to_numpy(dtype=np.float64)
                out["array_x"] = coord_y / 2.0
                out["array_y"] = -coord_x * math.sqrt(3.0) / 2.0
                out["overlay_x"] = np.nan
                out["overlay_y"] = np.nan
                return out
    parsed_rows: List[float] = []
    parsed_cols: List[float] = []
    parsed_ok = True
    for spot in out["spot"].tolist():
        match = PIXEL_RE.match(str(spot))
        if match is None:
            parsed_ok = False
            break
        parsed_rows.append(float(match.group(1)))
        parsed_cols.append(float(match.group(2)))
    if parsed_ok and parsed_rows:
        row_arr = np.asarray(parsed_rows, dtype=np.float64)
        col_arr = np.asarray(parsed_cols, dtype=np.float64)
        out["array_x"] = col_arr / 2.0
        out["array_y"] = -row_arr * math.sqrt(3.0) / 2.0
        out["overlay_x"] = np.nan
        out["overlay_y"] = np.nan
        return out
    n = int(out.shape[0])
    ncols = int(math.ceil(math.sqrt(max(n, 1))))
    idx = np.arange(n, dtype=np.float64)
    out["array_x"] = idx % float(ncols)
    out["array_y"] = -(idx // float(ncols))
    out["overlay_x"] = np.nan
    out["overlay_y"] = np.nan
    return out


def plot_metric_panel(
    *,
    fig,
    ax,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    metric: str,
    title: str,
    image_rgb: Optional[np.ndarray] = None,
    point_size: float = 14.0,
    bg_point_size: float = 5.0,
    af_enhanced: bool = False,
) -> None:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm

    af_cmap = LinearSegmentedColormap.from_list("spvar_af", ["#084594", "#2171B5", "#F16913", "#7F2704"])
    count_cmap = LinearSegmentedColormap.from_list("spvar_count", ["#08306B", "#2166AC", "#7B2D8B", "#C71585", "#CB181D"])

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    val_arr = np.asarray(values, dtype=np.float64)

    if image_rgb is not None:
        ax.imshow(image_rgb, origin="upper")
        ax.scatter(x_arr, y_arr, s=float(bg_point_size), c="#B3B3B3", alpha=0.45, linewidths=0.0)
        ax.set_xlim(0, image_rgb.shape[1])
        ax.set_ylim(image_rgb.shape[0], 0)
        ax.axis("off")
    else:
        ax.scatter(x_arr, y_arr, s=float(point_size), c="#D9D9D9", alpha=0.5, linewidths=0.0)
        ax.set_aspect("equal", "box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax.set_title(title, fontsize=10, fontweight="bold")

    if metric == "vaf":
        cmap = af_cmap
        if bool(af_enhanced):
            # Keep covered AF=0 spots in the gray background and emphasize positive low-AF signal.
            mask = np.isfinite(val_arr) & (val_arr > 0.0)
            label = "Allele frequency (%)\n(point area scales with sqrt(AF))"
            norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0)
            tick_values = [0.0, 0.1, 0.25, 0.5, 1.0]
            tick_labels = ["0", "10", "25", "50", "100"]
            color_values = val_arr[mask]
            point_sizes = float(point_size) * (
                1.25 + 2.75 * np.sqrt(np.clip(color_values, 0.0, 1.0))
            )
        else:
            mask = np.isfinite(val_arr)
            label = "Allele frequency (%)"
            if np.any(mask):
                q10, q90 = np.nanquantile(val_arr[mask], [0.1, 0.9])
                q10 = float(np.clip(q10, 0.0, 1.0))
                q90 = float(np.clip(q90, 0.0, 1.0))
                if not np.isfinite(q10) or not np.isfinite(q90) or q90 <= q10:
                    vmin = float(np.nanmin(val_arr[mask]))
                    vmax = float(np.nanmax(val_arr[mask]))
                    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                        vmin, vmax = 0.0, 1.0
                    else:
                        vmin = float(np.clip(vmin, 0.0, 1.0))
                        vmax = float(np.clip(vmax, 0.0, 1.0))
                        if vmax <= vmin:
                            vmin, vmax = 0.0, 1.0
                else:
                    vmin, vmax = q10, q90
            else:
                vmin, vmax = 0.0, 1.0
            norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
            tick_values = [vmin, (vmin + vmax) / 2.0, vmax]
            tick_labels = [
                f"{vmin * 100.0:.1f}",
                f"{((vmin + vmax) / 2.0) * 100.0:.1f}",
                f"{vmax * 100.0:.1f}",
            ]
            color_values = val_arr[mask]
    else:
        positive = np.isfinite(val_arr) & (val_arr > 0.0)
        vmax_raw = float(np.nanmax(val_arr[positive])) if np.any(positive) else 1.0
        norm = Normalize(vmin=0.0, vmax=math.log1p(max(vmax_raw, 1.0)))
        cmap = count_cmap
        label = "Read count log(x+1)"
        tick_raw = [x for x in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0] if x <= float(vmax_raw)]
        if not tick_raw:
            tick_raw = [0.0, 1.0]
        elif tick_raw[-1] < 1.0:
            tick_raw.append(1.0)
        tick_values = [math.log1p(x) for x in tick_raw]
        tick_labels = [f"{int(x)}" if float(x).is_integer() else f"{x:g}" for x in tick_raw]
        mask = positive
        color_values = np.log1p(val_arr[mask])
    if np.any(mask):
        if metric == "vaf" and bool(af_enhanced):
            plot_indices = np.flatnonzero(mask)
            draw_order = np.argsort(color_values, kind="stable")
            plot_indices = plot_indices[draw_order]
            color_values = color_values[draw_order]
            point_sizes = point_sizes[draw_order]
            ax.scatter(
                x_arr[plot_indices],
                y_arr[plot_indices],
                s=point_sizes,
                c=color_values,
                cmap=cmap,
                norm=norm,
                linewidths=0.15,
                edgecolors="white",
            )
        else:
            ax.scatter(
                x_arr[mask],
                y_arr[mask],
                s=float(point_size),
                c=color_values,
                cmap=cmap,
                norm=norm,
                linewidths=0.0,
            )
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_ticks(tick_values)
    cbar.set_ticklabels(tick_labels)


def render_variant_figure(
    *,
    variant_id: str,
    display_rank: int,
    ad_row: np.ndarray,
    dp_row: np.ndarray,
    vaf_row: np.ndarray,
    layout_df: pd.DataFrame,
    out_path: Path,
    image_rgb: Optional[np.ndarray],
    dpi: int,
    af_enhanced: bool = False,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layout_idx = layout_df["matrix_idx"].to_numpy(dtype=np.int64)
    ad_sel = np.asarray(ad_row, dtype=np.float32)[layout_idx]
    dp_sel = np.asarray(dp_row, dtype=np.float32)[layout_idx]
    vaf_sel = np.asarray(vaf_row, dtype=np.float32)[layout_idx]
    wt_sel = np.where(np.isfinite(ad_sel) & np.isfinite(dp_sel), np.maximum(dp_sel - ad_sel, 0.0), np.nan)

    overlay_x = layout_df["overlay_x"].to_numpy(dtype=np.float64)
    overlay_y = layout_df["overlay_y"].to_numpy(dtype=np.float64)
    can_overlay = image_rgb is not None and np.isfinite(overlay_x).all() and np.isfinite(overlay_y).all()

    if np.isfinite(overlay_x).all() and np.isfinite(overlay_y).all():
        spatial_x = overlay_x
        spatial_y = -overlay_y
    else:
        spatial_x = layout_df["array_x"].to_numpy(dtype=np.float64)
        spatial_y = layout_df["array_y"].to_numpy(dtype=np.float64)
    n_rows = 2 if can_overlay else 1
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 10 if can_overlay else 5), dpi=int(max(dpi, 72)))
    axes_arr = np.atleast_2d(axes)

    top_panels = (
        ("vaf", "AF (spatial)", spatial_x, spatial_y, vaf_sel, None),
        ("count", "Mut count (spatial)", spatial_x, spatial_y, ad_sel, None),
        ("count", "WT count (spatial)", spatial_x, spatial_y, wt_sel, None),
    )
    for ax, (metric, title, x, y, values, image) in zip(axes_arr[0], top_panels):
        plot_metric_panel(
            fig=fig,
            ax=ax,
            x=x,
            y=y,
            values=values,
            metric=metric,
            title=title,
            image_rgb=image,
            af_enhanced=bool(af_enhanced),
        )
    if can_overlay:
        bottom_panels = (
            ("vaf", "AF (overlay)", overlay_x, overlay_y, vaf_sel, image_rgb),
            ("count", "Mut count (overlay)", overlay_x, overlay_y, ad_sel, image_rgb),
            ("count", "WT count (overlay)", overlay_x, overlay_y, wt_sel, image_rgb),
        )
        for ax, (metric, title, x, y, values, image) in zip(axes_arr[1], bottom_panels):
            plot_metric_panel(
                fig=fig,
                ax=ax,
                x=x,
                y=y,
                values=values,
                metric=metric,
                title=title,
                image_rgb=image,
                af_enhanced=bool(af_enhanced),
            )
    fig.suptitle(f"rank{int(display_rank):03d}  {variant_id}", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(max(dpi, 72)), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def resolve_output_obj_path(spec: Optional[str], out_dir: Path) -> Optional[Path]:
    if spec is None:
        return None
    if spec == "__AUTO__":
        return out_dir / "var6panel_payload.pkl.gz"
    path = Path(str(spec)).expanduser()
    if path.suffix.lower() not in {".pkl", ".gz"}:
        path = path / "var6panel_payload.pkl.gz"
    return path.resolve()


def write_output_obj(
    *,
    out_path: Path,
    variant_ids: Sequence[str],
    ad: np.ndarray,
    dp: np.ndarray,
    vaf: np.ndarray,
    layout_df: pd.DataFrame,
    image_rgb: Optional[np.ndarray],
    dpi: int,
    source_note: str,
    matrix_source_note: Sequence[str],
) -> None:
    layout_idx = layout_df["matrix_idx"].to_numpy(dtype=np.int64)
    layout_payload = {
        "spot_names": layout_df["spot"].astype(str).tolist(),
        "array_x": layout_df["array_x"].to_numpy(dtype=np.float32),
        "array_y": layout_df["array_y"].to_numpy(dtype=np.float32),
        "overlay_x": layout_df["overlay_x"].to_numpy(dtype=np.float32),
        "overlay_y": layout_df["overlay_y"].to_numpy(dtype=np.float32),
    }
    variants_payload: List[Dict[str, object]] = []
    for idx, variant_id in enumerate(variant_ids, start=1):
        ad_sel = np.asarray(ad[idx - 1], dtype=np.float32)[layout_idx]
        dp_sel = np.asarray(dp[idx - 1], dtype=np.float32)[layout_idx]
        vaf_sel = np.asarray(vaf[idx - 1], dtype=np.float32)[layout_idx]
        wt_sel = np.where(np.isfinite(ad_sel) & np.isfinite(dp_sel), np.maximum(dp_sel - ad_sel, 0.0), np.nan).astype(np.float32)
        variants_payload.append(
            {
                "variant_id": str(variant_id),
                "display_rank": int(idx),
                "ad": ad_sel,
                "dp": dp_sel,
                "vaf": vaf_sel,
                "wt": wt_sel,
            }
        )
    payload = {
        "format": "drawVAR6panel_payload_v1",
        "variant_input": str(source_note),
        "matrix_source": [str(x) for x in matrix_source_note],
        "image_rgb": None if image_rgb is None else np.asarray(image_rgb, dtype=np.uint8),
        "layout": layout_payload,
        "variants": variants_payload,
        "style_defaults": {
            "point_size": 14.0,
            "bg_point_size": 5.0,
            "dpi": int(dpi),
            "spatial_bg_alpha": 0.50,
            "overlay_bg_alpha": 0.45,
            "af_cmap": ["#084594", "#2171B5", "#F16913", "#7F2704"],
            "count_cmap": ["#08306B", "#2166AC", "#7B2D8B", "#C71585", "#CB181D"],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".gz":
        with gzip.open(out_path, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(out_path, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> int:
    args = parse_args()

    variant_values, variant_input_path = load_variant_lines_from_spec(str(args.variant_input))
    targets = unique_preserve_order(variant_values)
    target_keys = {canonical_variant_key(value) for value in targets}

    enhanced_variant_keys: set[str] = set()
    if args.af_enhanced_variants:
        enhanced_values, _ = load_variant_lines_from_spec(str(args.af_enhanced_variants))
        enhanced_variant_keys = {
            canonical_variant_key(value) for value in enhanced_values
        }
        unknown_enhanced = sorted(enhanced_variant_keys.difference(target_keys))
        if unknown_enhanced:
            raise SystemExit(
                "--af-enhanced-variants contains variants absent from "
                f"--variant-input: {unknown_enhanced}"
            )
    display_rank_by_key: Dict[str, int] = {}
    if args.display_ranks:
        rank_tokens = [
            token.strip() for token in str(args.display_ranks).split(",")
            if token.strip()
        ]
        if len(rank_tokens) != len(targets):
            raise SystemExit(
                "--display-ranks must contain exactly one rank for each "
                f"--variant-input value ({len(targets)} expected, {len(rank_tokens)} found)"
            )
        try:
            display_ranks = [int(token) for token in rank_tokens]
        except ValueError as exc:
            raise SystemExit("--display-ranks values must be integers") from exc
        if any(rank < 1 for rank in display_ranks):
            raise SystemExit("--display-ranks values must be positive integers")
        display_rank_by_key = {
            canonical_variant_key(variant): int(rank)
            for variant, rank in zip(targets, display_ranks)
        }
    variation_matrix_arg = str(args.variation_matrix).strip() if args.variation_matrix else None
    bam_arg = str(args.bam).strip() if args.bam else None
    spot_meta_arg = str(args.spot_meta_tsv).strip() if args.spot_meta_tsv else None
    auto_resolved: List[str] = []

    if args.result_dir is not None:
        output_root, result_dir = detect_output_layout(Path(args.result_dir))
        sample_prefix = guess_sample_prefix(output_root, result_dir)
        if variation_matrix_arg is None:
            resolved_matrix = resolve_result_variation_matrix(
                explicit=None,
                output_root=output_root,
                result_dir=result_dir,
                sample_prefix=sample_prefix,
            )
            if resolved_matrix is not None:
                variation_matrix_arg = str(resolved_matrix)
                auto_resolved.append(f"variation_matrix={resolved_matrix}")
        if bam_arg is None:
            resolved_bam = resolve_result_bam(
                explicit=None,
                output_root=output_root,
                result_dir=result_dir,
                sample_prefix=sample_prefix,
            )
            if resolved_bam is not None:
                bam_arg = str(resolved_bam)
                auto_resolved.append(f"bam={resolved_bam}")
        if spot_meta_arg is None:
            resolved_spot_meta = resolve_result_spot_meta(
                explicit=None,
                output_root=output_root,
                result_dir=result_dir,
                sample_prefix=sample_prefix,
            )
            if resolved_spot_meta is not None:
                spot_meta_arg = str(resolved_spot_meta)
                auto_resolved.append(f"spot_meta={resolved_spot_meta}")
    if variation_matrix_arg is None and bam_arg is None:
        raise SystemExit("Failed to resolve either a variation matrix or a BAM source")
    for item in auto_resolved:
        log(f"[INFO] drawVAR6panel: auto-resolved from --result-dir: {item}")
    spot_meta_tsv = Path(spot_meta_arg).expanduser().resolve() if spot_meta_arg else None
    patho_img = Path(args.patho_img).expanduser().resolve() if args.patho_img else None
    if args.result_dir is not None and patho_img is not None and spot_meta_tsv is None:
        log("[WARN] drawVAR6panel: could not auto-resolve spot_meta.tsv from --result-dir; overlay panels may be disabled")
    with tempfile.TemporaryDirectory(prefix="drawVAR6panel_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)

        spot_names: Optional[List[str]] = None
        payload_map: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
        missing_after_matrix = list(targets)

        if variation_matrix_arg is not None:
            matrix_path = Path(variation_matrix_arg).expanduser().resolve()
            default_out_base = matrix_path.parent
            matrix_source_note = [str(matrix_path)]
            matrix_spot_names, matrix_variant_ids, matrix_ad, matrix_dp, matrix_vaf, missing_after_matrix = load_selected_variant_rows(
                matrix_path,
                targets,
                warn_missing=False,
            )
            spot_names = list(matrix_spot_names)
            payload_map.update(build_variant_payload_map(matrix_variant_ids, matrix_ad, matrix_dp, matrix_vaf))
            log(
                "[INFO] drawVAR6panel: "
                f"matrix variants found={len(matrix_variant_ids)}, missing={len(missing_after_matrix)}"
            )
        else:
            matrix_source_note = []
        if bam_arg is not None and missing_after_matrix:
            bam_path = Path(bam_arg).expanduser().resolve()
            if variation_matrix_arg is None:
                default_out_base = bam_path.parent
            remaining_for_bam = list(missing_after_matrix)

            direct_bam_variants = [value for value in remaining_for_bam if variant_requires_direct_bam_scan(value)]
            if direct_bam_variants:
                if spot_names is not None:
                    direct_spot_names = list(spot_names)
                elif args.pixelloc:
                    direct_spot_names = load_spot_names_from_pixelloc(Path(args.pixelloc).expanduser().resolve())
                elif spot_meta_tsv is not None:
                    direct_spot_names = load_spot_names_from_spot_meta(spot_meta_tsv)
                else:
                    raise SystemExit(
                        "Direct BAM scan for multi-base substitutions requires --pixelloc or --spot-meta-tsv when no matrix is available"
                    )
                direct_payload_map = build_direct_payload_map_from_bam(
                    bam_path=bam_path,
                    variant_values=direct_bam_variants,
                    spot_names=direct_spot_names,
                    threads=int(args.threads),
                    bam2mat_awk=args.bam2mat_awk,
                )
                if spot_names is None:
                    spot_names = list(direct_spot_names)
                payload_map.update(direct_payload_map)
                matrix_source_note.append(f"direct BAM read scan from {bam_path}")
                remaining_for_bam = [value for value in remaining_for_bam if not variant_requires_direct_bam_scan(value)]
            if remaining_for_bam:
                if not args.ref_fasta:
                    if variation_matrix_arg is None:
                        raise SystemExit("BAM mode requires --ref-fasta for variants that need samtools mpileup")
                    log(
                        "[WARN] drawVAR6panel: "
                        f"skipping BAM mpileup fallback for {len(remaining_for_bam)} matrix-missing variants "
                        "because --ref-fasta was not provided"
                    )
                else:
                    ref_fasta = Path(args.ref_fasta).expanduser().resolve()
                    if spot_names is not None:
                        mpileup_spot_names = list(spot_names)
                    elif args.pixelloc:
                        mpileup_spot_names = load_spot_names_from_pixelloc(Path(args.pixelloc).expanduser().resolve())
                    elif spot_meta_tsv is not None:
                        mpileup_spot_names = load_spot_names_from_spot_meta(spot_meta_tsv)
                    else:
                        raise SystemExit("BAM mode requires --pixelloc or --spot-meta-tsv")
                    try:
                        bam_payload_map = build_mpileup_payload_map_from_bam(
                            bam_path=bam_path,
                            ref_fasta=ref_fasta,
                            variant_values=remaining_for_bam,
                            spot_names=mpileup_spot_names,
                            threads=int(args.threads),
                            bam2mat_awk=args.bam2mat_awk,
                            temp_dir=temp_dir,
                        )
                    except RuntimeError as exc:
                        raise SystemExit(f"[ERROR] drawVAR6panel: {exc}") from exc
                    if spot_names is None:
                        spot_names = list(mpileup_spot_names)
                    payload_map.update(bam_payload_map)
                    if variation_matrix_arg is None:
                        matrix_source_note.append(f"samtools mpileup from {bam_path}")
                    else:
                        matrix_source_note.append(f"BAM samtools mpileup fallback from {bam_path}")
        if args.out_dir is None:
            out_dir = default_out_base / "figure" / "var6panel"
        else:
            out_dir = Path(args.out_dir).expanduser().resolve()
        if spot_names is None:
            raise SystemExit("Failed to resolve any matrix source")
        variant_ids, ad, dp, vaf, missing = assemble_selected_variant_rows(targets, spot_names, payload_map)
        if missing:
            log(f"[WARN] drawVAR6panel: {len(missing)} requested variants were not found. Examples: {missing[:5]}")
        if not variant_ids:
            source_note = str(variant_input_path) if variant_input_path is not None else "inline list"
            log(
                "[WARN] drawVAR6panel: "
                f"no requested variants were found in the provided matrix/BAM sources; variant_input={source_note}; no figures written"
            )
            return 0
        layout_df = build_layout_frame(spot_names, spot_meta_tsv)

        image_rgb: Optional[np.ndarray] = None
        if patho_img is not None:
            try:
                image_rgb = np.clip(load_rgb_image(str(patho_img)), 0.0, 255.0).astype(np.uint8)
            except Exception as exc:
                log(f"[WARN] drawVAR6panel: failed to load pathology image ({exc}); overlay panels disabled")
                image_rgb = None
        if image_rgb is not None:
            overlay_x = layout_df["overlay_x"].to_numpy(dtype=np.float32)
            overlay_y = layout_df["overlay_y"].to_numpy(dtype=np.float32)
            if np.isfinite(overlay_x).all() and np.isfinite(overlay_y).all():
                image_x, image_y = spot_meta_coords_to_image_frame(overlay_x, overlay_y, image_rgb)
                layout_df = layout_df.copy()
                layout_df["overlay_x"] = image_x
                layout_df["overlay_y"] = image_y
            else:
                image_rgb = None
        source_note = str(variant_input_path) if variant_input_path is not None else "inline list"
        output_obj_path = resolve_output_obj_path(args.output_obj, out_dir)
        if output_obj_path is not None:
            write_output_obj(
                out_path=output_obj_path,
                variant_ids=variant_ids,
                ad=ad,
                dp=dp,
                vaf=vaf,
                layout_df=layout_df,
                image_rgb=image_rgb,
                dpi=int(args.dpi),
                source_note=source_note,
                matrix_source_note=matrix_source_note,
            )
            log(f"[INFO] drawVAR6panel: wrote output object to {output_obj_path}")
        for idx, variant_id in enumerate(variant_ids, start=1):
            variant_key = canonical_variant_key(variant_id)
            display_rank = display_rank_by_key.get(
                variant_key,
                int(args.rank_start) + int(idx) - 1,
            )
            out_path = out_dir / f"rank{int(display_rank):03d}_{safe_file_token(variant_id)}.png"
            render_variant_figure(
                variant_id=str(variant_id),
                display_rank=int(display_rank),
                ad_row=ad[idx - 1],
                dp_row=dp[idx - 1],
                vaf_row=vaf[idx - 1],
                layout_df=layout_df,
                out_path=out_path,
                image_rgb=image_rgb,
                dpi=int(args.dpi),
                af_enhanced=(
                    bool(args.af_enhanced)
                    or variant_key in enhanced_variant_keys
                ),
            )
        log(
            "[INFO] drawVAR6panel: "
            f"variants_drawn={len(variant_ids)}, spots={len(spot_names)}, variant_input={source_note}, matrix_source={'; '.join(matrix_source_note)}, out_dir={out_dir}"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
