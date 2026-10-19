#!/usr/bin/env python3
"""
RNA variant-level quality filtering from a VCF/list plus a BAM file.

This script implements variant-level filters for SNV candidates:

1. FAIL_LOW_BQ
   QMean <= 20 by default.

2. FAIL_MISMATCH_BIAS
   One-sided ALT-vs-WT adjusted curated-alignment NM test with
   p <= 0.0001 by default,
   plus median(ALT_NM_adj) - median(WT_NM) >= 5.
   Only standard NM is used; zN/zP and STAR nM are not substitutes. Missing
   NM on any selected SNV observation gives FAIL_MISSING_NM; too few
   observations for a bias test are reported as NOT_TESTABLE without adding a
   new failure criterion. Existing standard NM is retained; only missing metrics
   are resolved at candidates passing every other QC gate. STAR nM is never an alias.

3. FAIL_READ_END_BIAS
   One-sided ALT-vs-WT distance-to-nearest-end test with p <= 0.0001 by default,
   plus median ALT distance <= 5 bp,
   plus median WT distance - median ALT distance >= 5 bp.
   Nearest end includes the aligned read end, CIGAR N splice boundaries, and
   soft-clip boundaries.

4. FAIL_FFPE_ARTIFACT
   Optional FFPE C>T/G>A artifact screen enabled by --sample-desc ffpe or
   --ffpe-filter. In stranded mode, only C>T-oriented ALT support is filtered;
   variants pass this gate unless oriented ALT fraction >= 0.90 and
   (VAF < 0.25 or ALT depth < 3). Orientation is evaluated per fragment:
   read 2 of a pair is flipped to its mate's strand (flag 0x80 with 0x10), so
   paired-end libraries do not split one fragment's support across strands.

5. FAIL_DBIT_STRIP
   Optional DBiT/strip artifact screen enabled by --sample-desc dbit or
   --strip-exclude. ALT and WT support must each span at least one discrete
   x/y axis position, ALT axis ratio must be <= 10, and ALT short-axis
   fraction must be >= 0.

Coordinate convention:
- Input variants use VCF convention: 1-based POS.
- Internally, BAM reference coordinates use 0-based positions.

Dependencies:
- Required: samtools in PATH, or pass --samtools.
- Optional: scipy. If scipy is not available, a normal-approximation
  Mann-Whitney U test fallback is used.

Example:
    python variant_quality_filter.py \
        --variants candidates.vcf.gz \
        --bam sample.bam \
        --output rna_variant_qc.tsv

UMI mode example:
    python variant_quality_filter.py \
        --variants candidates.vcf.gz \
        --bam sample.bam \
        --umi-tag UB \
        --cell-tag CB \
        --output rna_variant_qc.umi.tsv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spVarpy import defaults
from qc_cache import content_digest, file_identity, write_qc_context

try:
    from scipy.stats import mannwhitneyu as _scipy_mannwhitneyu
except Exception:  # pragma: no cover - fallback is tested by disabling scipy externally.
    _scipy_mannwhitneyu = None


@dataclass(frozen=True)
class Variant:
    """A single SNV candidate in VCF-style coordinates."""

    chrom: str
    pos: int  # 1-based position
    ref: str
    alt: str
    variant_id: str = ""


def _is_nan(x: Any) -> bool:
    try:
        return math.isnan(float(x))
    except Exception:
        return True


def _clean_numeric(values: Iterable[Any]) -> list[float]:
    out: list[float] = []
    for value in values:
        if value is None:
            continue
        try:
            value_float = float(value)
        except Exception:
            continue
        if not math.isnan(value_float):
            out.append(value_float)
    return out


def _mean(values: Iterable[Any]) -> float:
    vals = _clean_numeric(values)
    if not vals:
        return math.nan
    return float(sum(vals) / len(vals))


def _median(values: Iterable[Any]) -> float:
    vals = sorted(_clean_numeric(values))
    n = len(vals)
    if n == 0:
        return math.nan
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return float((vals[mid - 1] + vals[mid]) / 2.0)


def _fmt(value: Any) -> str:
    """Format output values for TSV writing."""
    if value is None:
        return "NA"
    if isinstance(value, float) and math.isnan(value):
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


SAMPLE_DESC_CHOICES = {"ffpe", "dbit", "liquidtumor"}
STRIP_MIN_AXIS_POSITIONS = 1.0
STRIP_MAX_ALT_AXIS_RATIO = 10.0
STRIP_MIN_ALT_SHORT_AXIS_FRACTION = 0.0


def _parse_sample_desc(value: Optional[str]) -> set[str]:
    if value is None:
        return set()
    out: set[str] = set()
    for token in str(value).replace(";", ",").split(","):
        item = token.strip().lower().replace("-", "")
        if item:
            out.add(item)
    unknown = sorted(item for item in out if item not in SAMPLE_DESC_CHOICES)
    if unknown:
        raise ValueError(f"--sample-desc contains unsupported values: {','.join(unknown)}")
    return out


def _norm_spot_name(value: object) -> str:
    return str(value).strip().replace("x", "_")


def _spot_lookup_keys(value: object) -> list[str]:
    text = str(value).strip()
    if text == "":
        return []
    keys = [text, _norm_spot_name(text)]
    if ":STQ:" in text:
        spot = text.split(":STQ:", 1)[0]
        keys.extend([spot, _norm_spot_name(spot)])
    if "|:_:|" in text:
        suffix = text.split("|:_:|", 1)[1]
        barcode = suffix.split(":", 1)[0].strip()
        if barcode:
            keys.extend([barcode, _norm_spot_name(barcode)])
    out: list[str] = []
    seen: set[str] = set()
    for key in keys:
        if key and key not in seen:
            out.append(key)
            seen.add(key)
    return out


def _open_text(path: str | Path):
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt", encoding="utf-8")
    return open(text, "rt", encoding="utf-8")


def _spot_axis_from_name(value: object) -> Optional[tuple[str, str]]:
    parts = _norm_spot_name(value).split("_", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def load_spot_axis_map(path: Optional[str]) -> dict[str, tuple[str, str]]:
    if path is None or str(path).strip() == "":
        return {}
    axis_map: dict[str, tuple[str, str]] = {}
    coord_pairs = [("X", "Y"), ("x", "y"), ("array_col", "array_row"), ("col", "row")]
    with _open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            return axis_map
        key_col = "spot" if "spot" in fieldnames else ("pixel" if "pixel" in fieldnames else fieldnames[0])
        coord_pair = next((pair for pair in coord_pairs if pair[0] in fieldnames and pair[1] in fieldnames), None)
        if coord_pair is None:
            return axis_map
        for row in reader:
            spot = str(row.get(key_col, "")).strip()
            if spot == "":
                continue
            x_value = str(row.get(coord_pair[0], "")).strip()
            y_value = str(row.get(coord_pair[1], "")).strip()
            if x_value == "" or y_value == "":
                continue
            for key in _spot_lookup_keys(spot):
                axis_map[key] = (x_value, y_value)
    return axis_map


def _first_nonempty(values: Iterable[Any]) -> str:
    for value in values:
        text = str(value).strip()
        if text:
            return text
    return ""


def _axis_position_counts(
    observations: list[dict[str, Any]],
    spot_axis_map: Mapping[str, tuple[str, str]],
) -> tuple[float, float, float]:
    x_values: set[str] = set()
    y_values: set[str] = set()
    seen_spots: set[str] = set()
    for obs in observations:
        spot = str(obs.get("spot", "")).strip()
        if spot == "":
            continue
        axis_pair = None
        for key in _spot_lookup_keys(spot):
            axis_pair = spot_axis_map.get(key)
            if axis_pair is not None:
                break
        norm_spot = _norm_spot_name(spot)
        if norm_spot in seen_spots:
            continue
        if axis_pair is None:
            axis_pair = _spot_axis_from_name(spot)
        if axis_pair is None:
            continue
        seen_spots.add(norm_spot)
        x_values.add(str(axis_pair[0]))
        y_values.add(str(axis_pair[1]))
    return float(len(x_values)), float(len(y_values)), float(len(seen_spots))


def _strip_exclude_metrics(
    alt_obs: list[dict[str, Any]],
    wt_obs: list[dict[str, Any]],
    spot_axis_map: Mapping[str, tuple[str, str]],
) -> tuple[str, bool, float, float, float, float, float, float, float]:
    alt_x, alt_y, n_alt = _axis_position_counts(alt_obs, spot_axis_map)
    wt_x, wt_y, _n_wt = _axis_position_counts(wt_obs, spot_axis_map)
    alt_axis_min = min(alt_x, alt_y)
    alt_axis_max = max(alt_x, alt_y)
    alt_axis_ratio = alt_axis_max / alt_axis_min if alt_axis_min > 0.0 else math.inf
    alt_short_axis_fraction = alt_axis_min / n_alt if n_alt > 0.0 else 0.0
    strp_include = (
        alt_x >= STRIP_MIN_AXIS_POSITIONS
        and alt_y >= STRIP_MIN_AXIS_POSITIONS
        and wt_x >= STRIP_MIN_AXIS_POSITIONS
        and wt_y >= STRIP_MIN_AXIS_POSITIONS
        and alt_axis_ratio <= STRIP_MAX_ALT_AXIS_RATIO
        and alt_short_axis_fraction >= STRIP_MIN_ALT_SHORT_AXIS_FRACTION
    )
    verdict = "PASS" if strp_include else "DBIT_STRIP"
    return verdict, bool(strp_include), alt_axis_ratio, alt_short_axis_fraction, alt_x, alt_y, wt_x, wt_y, n_alt


def _fragment_reverse(obs: Mapping[str, Any]) -> bool:
    """Fragment-level orientation of one observation.

    ``fragment_reverse`` is the read strand with read 2 of a pair flipped so both
    mates report the same orientation. Observations that predate the field fall
    back to the raw read strand.
    """
    value = obs.get("fragment_reverse")
    if value is None:
        value = obs.get("is_reverse", False)
    return bool(value)


def _fragment_reverse_from_flag(flag: int) -> bool:
    is_reverse = bool(flag & 16)
    is_mate2 = bool(flag & 1) and bool(flag & 128)
    return is_reverse != is_mate2


def _ffpe_metrics(
    variant: Variant,
    alt_obs: list[dict[str, Any]],
    wt_obs: list[dict[str, Any]],
    mode: str,
) -> tuple[str, float, int, float]:
    ref = variant.ref.upper()
    alt = variant.alt.upper()
    alt_depth = int(len(alt_obs))
    ref_depth = int(len(wt_obs))
    alt_rev = sum(1 for obs in alt_obs if _fragment_reverse(obs))
    alt_fwd = alt_depth - alt_rev
    total_depth = ref_depth + alt_depth
    vaf = float(alt_depth / total_depth) if total_depth > 0 else 0.0
    strand_ratio = float(alt_fwd / alt_depth) if alt_depth > 0 else 1.0
    if (ref, alt) not in {("C", "T"), ("G", "A")}:
        return "PASS", vaf, alt_depth, strand_ratio
    if mode == "stranded":
        if alt_depth <= 0:
            return "PASS", vaf, alt_depth, strand_ratio
        oriented_fraction = float(alt_fwd / alt_depth) if (ref, alt) == ("C", "T") else float(alt_rev / alt_depth)
        if oriented_fraction < 0.90:
            return "PASS", vaf, alt_depth, strand_ratio
    verdict = "PASS" if vaf >= 0.25 and alt_depth >= 3 else "FFPE_ARTIFACT"
    return verdict, vaf, alt_depth, strand_ratio


def _rankdata_average_ties(values: list[float]) -> tuple[list[float], list[int]]:
    """Return average ranks and tie group sizes for a list of values."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    tie_sizes: list[int] = []

    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        # Ranks are 1-based. All tied values get the average rank.
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _mannwhitneyu_fallback(
    alt_values: list[float],
    wt_values: list[float],
    alternative: str,
) -> float:
    """
    Normal-approximation Mann-Whitney U p-value with tie correction.

    This is used only when scipy is unavailable. For small sample sizes, scipy's
    exact/asymptotic implementation is preferred when available.
    """
    n1 = len(alt_values)
    n2 = len(wt_values)
    if n1 == 0 or n2 == 0:
        return math.nan
    combined = alt_values + wt_values
    total_n = n1 + n2
    ranks, tie_sizes = _rankdata_average_ties(combined)
    rank_sum_alt = sum(ranks[:n1])
    u_alt = rank_sum_alt - n1 * (n1 + 1) / 2.0

    mean_u = n1 * n2 / 2.0

    if total_n <= 1:
        return math.nan
    tie_sum = sum(t**3 - t for t in tie_sizes)
    tie_adjusted_term = (total_n + 1) - tie_sum / (total_n * (total_n - 1))
    var_u = n1 * n2 * tie_adjusted_term / 12.0
    if var_u <= 0:
        return 1.0
    sd_u = math.sqrt(var_u)

    if alternative == "greater":
        # P(U >= observed U). Continuity correction moves toward the mean.
        z = (u_alt - mean_u - 0.5) / sd_u
        return max(0.0, min(1.0, 1.0 - _normal_cdf(z)))
    if alternative == "less":
        # P(U <= observed U). Continuity correction moves toward the mean.
        z = (u_alt - mean_u + 0.5) / sd_u
        return max(0.0, min(1.0, _normal_cdf(z)))
    z = abs((u_alt - mean_u) / sd_u)
    p_two = 2.0 * (1.0 - _normal_cdf(z))
    return max(0.0, min(1.0, p_two))


def _mannwhitneyu_pvalue(
    alt_values: Iterable[Any],
    wt_values: Iterable[Any],
    alternative: str,
    min_n: int,
) -> float:
    """Return one-sided Mann-Whitney U p-value, or NaN if insufficient data."""
    alt = _clean_numeric(alt_values)
    wt = _clean_numeric(wt_values)

    if len(alt) < min_n or len(wt) < min_n:
        return math.nan
    if _scipy_mannwhitneyu is not None:
        try:
            return float(_scipy_mannwhitneyu(alt, wt, alternative=alternative).pvalue)
        except Exception:
            return math.nan
    return _mannwhitneyu_fallback(alt, wt, alternative=alternative)


def _open_text_maybe_gzip(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def _looks_like_vcf_path(path: str) -> bool:
    lower = path.lower()
    return lower.endswith(".vcf") or lower.endswith(".vcf.gz") or lower.endswith(".bcf")


def _parse_variant_record(parts: list[str], line_number: int) -> Variant:
    if len(parts) < 4:
        raise ValueError(
            f"Variant table line {line_number} has fewer than 4 columns: {parts!r}"
        )
    chrom = parts[0]
    pos = int(parts[1])
    ref = parts[2].upper()
    alt = parts[3].upper()
    variant_id = parts[4] if len(parts) >= 5 else f"{chrom}:{pos}:{ref}:{alt}"
    return Variant(chrom=chrom, pos=pos, ref=ref, alt=alt, variant_id=variant_id)


def _parse_variant_text(text: str, line_number: int) -> Variant:
    value = str(text).strip()
    if ":" in value:
        parts = value.split(":")
    elif "," in value:
        parts = [x.strip() for x in value.split(",")]
    else:
        parts = value.split()
    if len(parts) == 3 and ">" in parts[2]:
        chrom, pos, ref_alt = parts
        ref, alt = ref_alt.split(">", 1)
        return Variant(chrom=chrom, pos=int(pos), ref=ref.upper(), alt=alt.upper(), variant_id=value)
    variant = _parse_variant_record(parts, line_number)
    return Variant(
        chrom=variant.chrom,
        pos=variant.pos,
        ref=variant.ref,
        alt=variant.alt,
        variant_id=value,
    )


def _load_variants_from_table(path: str) -> list[Variant]:
    """
    Load variants from a simple table.

    Accepted formats:
    - Headerless: chrom pos ref alt [id]
    - Headered: columns named chrom, pos, ref, alt, optional variant_id/id
    Delimiter may be tab, comma, or whitespace.
    """
    variants: list[Variant] = []

    with _open_text_maybe_gzip(path) as handle:
        first_data_line: Optional[str] = None
        buffered_lines: list[str] = []
        for raw in handle:
            # Skip VCF-style metadata lines but preserve a #CHROM header.
            if raw.startswith("##") or raw.strip() == "":
                continue
            first_data_line = raw.rstrip("\n")
            buffered_lines.append(first_data_line)
            break
        if first_data_line is None:
            return variants
        if "\t" in first_data_line:
            delimiter = "\t"
        elif "," in first_data_line:
            delimiter = ","
        else:
            delimiter = None  # whitespace
        def split_line(line: str) -> list[str]:
            if delimiter is None:
                return line.strip().split()
            return [x.strip() for x in line.rstrip("\n").split(delimiter)]
        first_parts = split_line(first_data_line)
        lower_first = [x.lower().lstrip("#") for x in first_parts]
        has_header = {"chrom", "pos", "ref", "alt"}.issubset(set(lower_first))
        if "variant" in lower_first:
            variant_col = lower_first.index("variant")
        elif "variant_id" in lower_first:
            variant_col = lower_first.index("variant_id")
        else:
            variant_col = None
        if has_header:
            header = lower_first
            col = {name: header.index(name) for name in header}
            id_col = col.get("variant_id", col.get("id"))

            # The handle is already past the header line.
            for line_number, line in enumerate((x.rstrip("\n") for x in handle), start=2):
                if line.startswith("##") or line.strip() == "":
                    continue
                parts = split_line(line)
                chrom = parts[col["chrom"]]
                pos = int(parts[col["pos"]])
                ref = parts[col["ref"]].upper()
                alt = parts[col["alt"]].upper()
                variant_id = (
                    parts[id_col]
                    if id_col is not None and id_col < len(parts)
                    else f"{chrom}:{pos}:{ref}:{alt}"
                )
                variants.append(Variant(chrom, pos, ref, alt, variant_id))
        elif variant_col is not None:
            for line_number, line in enumerate((x.rstrip("\n") for x in handle), start=2):
                if line.startswith("##") or line.strip() == "":
                    continue
                parts = split_line(line)
                if variant_col >= len(parts):
                    continue
                variants.append(_parse_variant_text(parts[variant_col], line_number))
        else:
            for line_number, line in enumerate(buffered_lines + [x.rstrip("\n") for x in handle], start=1):
                if line.startswith("##") or line.strip() == "":
                    continue
                variants.append(_parse_variant_record(split_line(line), line_number))
    return variants


def _load_variants_from_vcf(path: str) -> list[Variant]:
    variants: list[Variant] = []
    with _open_text_maybe_gzip(path) as handle:
        for raw in handle:
            if raw.startswith("#") or raw.strip() == "":
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            chrom = fields[0]
            pos = int(fields[1])
            rec_id = fields[2]
            ref = fields[3].upper()
            for alt in fields[4].split(","):
                alt = alt.strip().upper()
                if not alt:
                    continue
                variant_id = rec_id if rec_id and rec_id != "." else f"{chrom}:{pos}:{ref}:{alt}"
                variants.append(Variant(chrom=chrom, pos=pos, ref=ref, alt=alt, variant_id=variant_id))
    return variants


def load_variants(variants: Union[str, Iterable[Any]]) -> list[Variant]:
    """
    Load variants from a VCF/BCF path, a table path, or an in-memory iterable.

    In-memory accepted formats:
    - Variant(...)
    - {"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}
    - ("chr1", 100, "A", "G")
    - "chr1:100:A:G"
    """
    if isinstance(variants, str) and os.path.exists(variants):
        if _looks_like_vcf_path(variants):
            return _load_variants_from_vcf(variants)
        return _load_variants_from_table(variants)
    if isinstance(variants, str):
        if ":" in variants:
            parts = variants.split(":")
        elif "," in variants:
            parts = [x.strip() for x in variants.split(",")]
        else:
            parts = variants.split()
        return [_parse_variant_record(parts, line_number=0)]
    out: list[Variant] = []
    for item in variants:  # type: ignore[union-attr]
        if isinstance(item, Variant):
            out.append(item)
        elif isinstance(item, dict):
            chrom = str(item["chrom"])
            pos = int(item["pos"])
            ref = str(item["ref"]).upper()
            alt = str(item["alt"]).upper()
            variant_id = str(item.get("variant_id", item.get("id", f"{chrom}:{pos}:{ref}:{alt}")))
            out.append(Variant(chrom, pos, ref, alt, variant_id))
        elif isinstance(item, str):
            if ":" in item:
                parts = item.split(":")
            elif "," in item:
                parts = [x.strip() for x in item.split(",")]
            else:
                parts = item.split()
            out.append(_parse_variant_record(parts, line_number=0))
        else:
            chrom, pos, ref, alt = item[:4]
            variant_id = item[4] if len(item) >= 5 else f"{chrom}:{pos}:{ref}:{alt}"
            out.append(
                Variant(
                    chrom=str(chrom),
                    pos=int(pos),
                    ref=str(ref).upper(),
                    alt=str(alt).upper(),
                    variant_id=str(variant_id),
                )
            )
    return out


def _run_command(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )


def _ensure_samtools(samtools: str) -> str:
    if os.path.sep in samtools:
        if os.path.exists(samtools) and os.access(samtools, os.X_OK):
            return samtools
        raise FileNotFoundError(f"samtools executable is not runnable: {samtools}")
    resolved = shutil.which(samtools)
    if resolved is None:
        raise FileNotFoundError(f"samtools executable not found in PATH: {samtools}")
    return resolved


def _bam_index_path(bam_path: str) -> Optional[str]:
    candidates = [f"{bam_path}.bai", f"{bam_path}.crai"]
    if bam_path.endswith(".bam"):
        candidates.append(f"{bam_path[:-4]}.bai")
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _ensure_bam_index_samtools(bam_path: str, samtools: str, threads: int) -> None:
    index_path = _bam_index_path(bam_path)
    if index_path is not None and os.path.getmtime(index_path) >= os.path.getmtime(bam_path):
        return
    cmd = [samtools, "index", "-@", str(max(int(threads), 1)), bam_path]
    _run_command(cmd)


def _load_bam_references_samtools(bam_path: str, samtools: str) -> set[str]:
    proc = _run_command([samtools, "idxstats", bam_path])
    refs: set[str] = set()
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        chrom = line.split("\t", 1)[0]
        if chrom and chrom != "*":
            refs.add(chrom)
    return refs


def _resolve_contig_from_refs(refs: set[str], chrom: str) -> Optional[str]:
    if chrom in refs:
        return chrom
    if chrom.startswith("chr") and chrom[3:] in refs:
        return chrom[3:]
    with_chr = f"chr{chrom}"
    if with_chr in refs:
        return with_chr
    chrom_upper = chrom.upper()
    if chrom_upper in {"M", "MT"}:
        if "M" in refs:
            return "M"
        if "MT" in refs:
            return "MT"
        if "chrM" in refs:
            return "chrM"
    return None


NM_METRIC_DEFINITION = "curated-only-standard-NM;existing-preserved;missing-calmd;NM-last;v4"
NM_PROVENANCE_COLUMNS = [
    "nm_metric_source", "nm_alt_valid", "nm_wt_valid", "nm_missing_observations",
    "nm_original_observations", "nm_fragment_observations", "nm_curated_observations", "mismatch_test_status", "nm_evidence_scope",
]
NM_PREPARATION_HELP = (
    "NM is evaluated last, using the same curated BAM as other QC. Existing NM "
    "is used unchanged; only missing NM at otherwise-PASS candidates is calculated "
    "with --reference-fasta and cached. Missing selected-read NM is not PASS."
)


def _qc_nm(value: Any, source: Any) -> tuple[Optional[int], str]:
    """Accept a nonnegative integer metric with an explicit source."""
    if source not in {"curated", "original", "fragment"}:
        return None, "missing"
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+", text):
        return None, "missing"
    return int(text), str(source)


def _sam_qc_nm(optional: list[str]) -> tuple[Optional[int], str]:
    values = [item[5:] for item in optional if item.startswith("NM:i:")]
    return _qc_nm(values[0] if len(values) == 1 else None, "curated")


def _nm_observation_valid(obs: Mapping[str, Any]) -> bool:
    return (obs.get("nm_metric_source") in {"curated", "original", "fragment", "mixed"}
            and not bool(obs.get("nm_missing", False))
            and all(isinstance(obs.get(key), (int, float))
                    and math.isfinite(obs[key]) and obs[key] >= 0
                    for key in ("nm_raw", "nm_adj")))


def _nm_source(observations: list[dict[str, Any]]) -> str:
    if not observations or any(not _nm_observation_valid(obs) for obs in observations):
        return "missing"
    sources = {obs["nm_metric_source"] for obs in observations}
    return next(iter(sources)) if len(sources) == 1 else "mixed"


def _collapse_to_umi_observations(
    raw_observations: list[dict[str, Any]],
    umi_keys: list[tuple[Any, ...]],
) -> list[dict[str, Any]]:
    """
    Collapse raw read observations to simple UMI-level consensus observations.

    Consensus allele is the majority allele within a UMI group. Tied groups are
    skipped. Numeric features are summarized from reads supporting the consensus
    allele only.
    """
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for obs, key in zip(raw_observations, umi_keys):
        grouped[key].append(obs)
    consensus_observations: list[dict[str, Any]] = []

    for key, obs_list in grouped.items():
        allele_counts = Counter(obs["allele"] for obs in obs_list)
        if not allele_counts:
            continue
        top = allele_counts.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            continue
        consensus_allele = top[0][0]
        supporting = [obs for obs in obs_list if obs["allele"] == consensus_allele]
        if not supporting:
            continue
        consensus_observations.append(
            {
                "allele": consensus_allele,
                "baseq": _mean(obs["baseq"] for obs in supporting),
                "nm_raw": _median(obs["nm_raw"] for obs in supporting),
                "nm_adj": _median(obs["nm_adj"] for obs in supporting),
                # Do not turn a partially missing UMI into apparently valid evidence.
                "nm_missing": any(not _nm_observation_valid(obs) for obs in supporting),
                "nm_metric_source": _nm_source(supporting),
                "dist_end": _median(obs["dist_end"] for obs in supporting),
                "mapq": _median(obs["mapq"] for obs in supporting),
                "read_name": f"UMI:{'|'.join(str(x) for x in key)}",
                "spot": _first_nonempty(obs.get("spot", "") for obs in supporting),
                "is_reverse": bool(sum(1 for obs in supporting if bool(obs.get("is_reverse", False))) > (len(supporting) / 2.0)),
                "fragment_reverse": bool(sum(1 for obs in supporting if _fragment_reverse(obs)) > (len(supporting) / 2.0)),
            }
        )
    return consensus_observations


def _parse_int_or_none(value: Any) -> Optional[int]:
    try:
        text = str(value).strip()
        if text == "" or text == "*":
            return None
        return int(float(text))
    except Exception:
        return None


def _phred_char_to_int(ch: str) -> float:
    if not ch:
        return math.nan
    return float(max(ord(ch[0]) - 33, 0))


_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_REF_CONSUMING = {"M", "D", "N", "=", "X"}


def _chunked_by_size(items: list[Any], chunk_size: int) -> list[list[Any]]:
    if not items:
        return []
    chunk_size = max(int(chunk_size), 1)
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _contig_sort_key(contig: str) -> tuple[int, Any]:
    token = str(contig).strip()
    core = token[3:] if token.lower().startswith("chr") else token
    upper = core.upper()
    if upper in {"M", "MT"}:
        return (25, "")
    if upper == "X":
        return (23, "")
    if upper == "Y":
        return (24, "")
    try:
        return (int(core), "")
    except ValueError:
        return (100, token)


def _variant_chunk_sort_key(item: tuple[int, "Variant", str]) -> tuple[tuple[int, Any], int, int]:
    idx, variant, contig = item
    return (_contig_sort_key(contig), int(variant.pos), int(idx))


def _parse_cigar_text(cigar: str) -> list[tuple[str, int]]:
    if cigar in {"", "*"}:
        return []
    return [(op, int(length)) for length, op in _CIGAR_RE.findall(cigar)]


def _reference_end0(start0: int, cigar_ops: list[tuple[str, int]]) -> int:
    ref = int(start0)
    for op, length in cigar_ops:
        if op in _REF_CONSUMING:
            ref += int(length)
    return ref


def _query_alignment_bounds(cigar_ops: list[tuple[str, int]], query_len: int) -> tuple[int, int]:
    start = 0
    end = int(query_len)
    if cigar_ops and cigar_ops[0][0] == "S":
        start = int(cigar_ops[0][1])
    if cigar_ops and cigar_ops[-1][0] == "S":
        end = max(start, int(query_len) - int(cigar_ops[-1][1]))
    return start, end


def _query_pos_for_ref_pos(cigar_ops: list[tuple[str, int]], start0: int, ref_pos0: int) -> Optional[int]:
    ref = int(start0)
    query = 0
    for op, length in cigar_ops:
        length = int(length)
        if op in {"M", "=", "X"}:
            if ref <= ref_pos0 < ref + length:
                return query + (ref_pos0 - ref)
            ref += length
            query += length
        elif op in {"I", "S"}:
            query += length
        elif op in {"D", "N"}:
            if ref <= ref_pos0 < ref + length:
                return None
            ref += length
        elif op in {"H", "P"}:
            continue
    return None


def _distance_to_boundary_from_cigar(
    cigar_ops: list[tuple[str, int]],
    *,
    start0: int,
    query_pos: int,
    ref_pos0: int,
    query_len: int,
    boundary_cap: int,
) -> Optional[int]:
    distances: list[int] = []
    aln_start, aln_end = _query_alignment_bounds(cigar_ops, query_len)
    if cigar_ops:
        if cigar_ops[0][0] == "S":
            distances.append(abs(int(query_pos) - int(aln_start)))
        if cigar_ops[-1][0] == "S":
            distances.append(abs(int(query_pos) - int(aln_end - 1)))
    ref = int(start0)
    for op, length in cigar_ops:
        length = int(length)
        if op == "N":
            distances.append(abs(int(ref_pos0) - int(ref - 1)))
            distances.append(abs(int(ref_pos0) - int(ref + length)))
        if op in _REF_CONSUMING:
            ref += length
    if not distances:
        return None
    return int(min(min(distances), int(boundary_cap)))


def _sam_tag_value(optional_fields: list[str], tag: str) -> str:
    prefix = f"{tag}:"
    for field in optional_fields:
        if field.startswith(prefix):
            parts = field.split(":", 2)
            return parts[2] if len(parts) >= 3 else ""
    return "*"


def _write_bed_file(path: str, positions: Iterable[tuple[str, int]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for contig, pos in positions:
            pos0 = int(pos) - 1
            handle.write(f"{contig}\t{pos0}\t{pos0 + 1}\n")


def _overlap_keep_first(qname: str) -> bool:
    """HTSlib's X31/Wang 32-bit name tie-breaker (sam.c:tweak_overlap_quality)."""
    value = 0
    for char in qname.encode("utf-8"):
        value = (31 * value + char) & 0xFFFFFFFF
    value = (value + ~(value << 15)) & 0xFFFFFFFF
    value ^= value >> 10
    value = (value + (value << 3)) & 0xFFFFFFFF
    value ^= value >> 6
    value = (value + ~(value << 11)) & 0xFFFFFFFF
    value ^= value >> 16
    return bool(value & 1)


def _matrix_overlap_qname(qname: str, optional: list[str], read_name_rewrite: str) -> str:
    """Mirror addCB2readName.pl's PE name without changing the QC BAM."""
    if read_name_rewrite == "none" or ":STQ:" in qname:
        return qname
    if read_name_rewrite == "tenx-cb":
        spot = _sam_tag_value(optional, "CB")
        if spot in {"", "*"}:
            spot = _sam_tag_value(optional, "CR")
    else:
        x, y = _sam_tag_value(optional, "B1"), _sam_tag_value(optional, "B2")
        spot = f"{x}x{y}" if x not in {"", "*"} and y not in {"", "*"} else ""
    return f"{spot}:STQ:{qname}" if spot not in {"", "*"} else qname


def _paired_consensus_observation(first: dict[str, Any], second: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Match mpileup -Q1 fragment support; retain the selected read's raw QC features.

    HTSlib uses a name hash for agreeing bases and equal-quality disagreements,
    and the stronger call otherwise. Its adjusted quality determines inclusion,
    but is not substituted for the raw base quality in the QMean filter.
    """
    first_q = float(first["baseq"]) if not _is_nan(first["baseq"]) else -1.0
    second_q = float(second["baseq"]) if not _is_nan(second["baseq"]) else -1.0
    if first["_base"] == second["_base"]:
        chosen = first if _overlap_keep_first(first["_overlap_qname"]) else second
        adjusted_q = min(first_q + second_q, 200)
    else:
        if first_q == second_q:
            chosen = first if _overlap_keep_first(first["_overlap_qname"]) else second
        else:
            chosen = first if first_q > second_q else second
        adjusted_q = int(0.8 * max(first_q, second_q))
    return chosen if adjusted_q >= 1 else None


def _run_samtools_view_chunk(
    *,
    chunk: list[tuple[int, Variant, str]],
    bam_path: str,
    samtools: str,
    view_threads: int,
    tmp_dir: str,
    umi_tag: Optional[str],
    cell_tag: Optional[str],
    min_mapq: int,
    qmean_threshold: float,
    mismatch_p_threshold: float,
    mismatch_median_diff_threshold: float,
    distance_p_threshold: float,
    alt_near_distance_threshold: float,
    wt_alt_distance_diff_threshold: float,
    min_test_n: int,
    boundary_cap: int,
    skip_duplicates: bool,
    ignore_overlaps: bool,
    max_depth: int,
    subsample_frac: float,
    subsample_seed: int,
    ffpe_filter_mode: str,
    strip_exclude: bool,
    spot_axis_map: Mapping[str, tuple[str, str]],
    include_secondary: bool = False,
    read_name_rewrite: str = "none",
    evaluate_nm: bool = True,
) -> dict[int, dict[str, Any]]:
    by_position: dict[tuple[str, int], list[tuple[int, Variant]]] = defaultdict(list)
    contig_positions: dict[str, list[int]] = defaultdict(list)
    variant_lookup: dict[tuple[str, int], list[tuple[int, Variant]]] = defaultdict(list)
    for idx, variant, contig in chunk:
        pos0 = int(variant.pos) - 1
        key = (contig, pos0)
        by_position[key].append((idx, variant))
        variant_lookup[key].append((idx, variant))
    for contig, pos0 in by_position:
        contig_positions[contig].append(pos0)
    for contig in list(contig_positions):
        contig_positions[contig] = sorted(set(contig_positions[contig]))
    observations_by_index: dict[int, list[dict[str, Any]]] = {idx: [] for idx, _variant, _contig in chunk}
    umi_keys_by_index: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
    depth_truncated_by_index: dict[int, bool] = defaultdict(bool)
    pending_pairs: dict[int, dict[tuple[Any, ...], tuple[int, int]]] = defaultdict(dict)
    paired_indices: set[int] = set()

    bed_path = os.path.join(tmp_dir, f"positions.{os.getpid()}.{id(chunk)}.bed")
    _write_bed_file(bed_path, sorted((contig, pos0 + 1) for contig, pos0 in by_position))

    ff_mask = 4 + 512 + 2048 + (0 if include_secondary else 256)
    if skip_duplicates:
        ff_mask += 1024
    cmd = [
        samtools,
        "view",
        # -L alone streams the BAM; -M uses its index and deduplicates overlaps.
        "-M",
        "-@",
        str(max(int(view_threads), 0)),
        "-F",
        str(ff_mask),
        "-q",
        str(int(min_mapq)),
        "-L",
        bed_path,
        bam_path,
    ]
    if float(subsample_frac) < 1.0:
        frac = min(max(float(subsample_frac), 0.0), 0.999999)
        frac_digits = int(round(frac * 1_000_000))
        cmd[2:2] = ["-s", f"{int(subsample_seed)}.{frac_digits:06d}"]
    active: set[int] = {idx for idx, _variant, _contig in chunk}
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 11:
                continue
            qname = fields[0]
            try:
                flag = int(fields[1])
                contig = fields[2]
                read_start0 = int(fields[3]) - 1
                mapq = int(fields[4])
            except Exception:
                continue
            cigar = fields[5]
            seq = fields[9]
            qual = fields[10]
            optional = fields[11:]
            if contig not in contig_positions or cigar == "*" or seq == "*":
                continue
            cigar_ops = _parse_cigar_text(cigar)
            if not cigar_ops:
                continue
            read_end0 = _reference_end0(read_start0, cigar_ops)
            positions = contig_positions[contig]
            left = bisect_left(positions, read_start0)
            right = bisect_left(positions, read_end0)
            if left >= right:
                continue
            query_len = len(seq)
            aln_start, aln_end = _query_alignment_bounds(cigar_ops, query_len)
            nm_raw, nm_source = _sam_qc_nm(optional)
            umi_value = _sam_tag_value(optional, umi_tag) if umi_tag else ""
            cell_value = _sam_tag_value(optional, cell_tag) if cell_tag else ""
            spot_value = cell_value if cell_tag and cell_value not in {"", "*"} else qname
            if flag & 1 and ":STQ:" in spot_value:
                spot_value = spot_value.split(":STQ:", 1)[0]
            pair_key = None
            # Only properly paired, opposite-mate alignments can form an overlapping fragment.
            if ignore_overlaps and flag & 1 and flag & 2 and not flag & 8 and bool(flag & 64) != bool(flag & 128):
                overlap_qname = _matrix_overlap_qname(qname, optional, read_name_rewrite)
                if ":STQ:" in overlap_qname:
                    spot_value = overlap_qname.split(":STQ:", 1)[0]
                mate_start0 = _parse_int_or_none(fields[7])
                if fields[6] in {"=", contig} and mate_start0 is not None and mate_start0 > 0:
                    mate_start0 -= 1
                    if mate_start0 < read_end0:
                        mate_number = 1 if flag & 64 else 2
                        starts = (read_start0, mate_start0) if mate_number == 1 else (mate_start0, read_start0)
                        pair_key = (overlap_qname, _sam_tag_value(optional, "RG"), contig, *starts)
            for ref_pos0 in positions[left:right]:
                variants_here = variant_lookup.get((contig, ref_pos0), [])
                if not variants_here:
                    continue
                query_pos = _query_pos_for_ref_pos(cigar_ops, read_start0, ref_pos0)
                if query_pos is None or query_pos < 0 or query_pos >= query_len:
                    continue
                base = seq[query_pos].upper()
                baseq = _phred_char_to_int(qual[query_pos] if query_pos < len(qual) else "")
                dist_end = (
                    min(int(query_pos) - int(aln_start), int(aln_end - 1) - int(query_pos))
                    if aln_start <= query_pos < aln_end
                    else math.nan
                )
                dist_boundary = _distance_to_boundary_from_cigar(
                    cigar_ops,
                    start0=read_start0,
                    query_pos=query_pos,
                    ref_pos0=ref_pos0,
                    query_len=query_len,
                    boundary_cap=boundary_cap,
                )
                dist_end_values = _clean_numeric([dist_end, dist_boundary])
                if dist_end_values:
                    dist_end = int(min(dist_end_values))
                for idx, variant in variants_here:
                    if idx not in active:
                        continue
                    if base == variant.alt.upper():
                        allele_class = "ALT"
                    elif base == variant.ref.upper():
                        allele_class = "WT"
                    else:
                        allele_class = "OTHER"
                    if nm_raw is None:
                        nm_adj: Any = math.nan
                    elif allele_class == "ALT":
                        nm_adj = max(int(nm_raw) - 1, 0)
                    else:
                        nm_adj = int(nm_raw)
                    observation = {
                        "allele": allele_class,
                        "baseq": baseq,
                        "nm_raw": nm_raw if nm_raw is not None else math.nan,
                        "nm_adj": nm_adj,
                        "nm_metric_source": nm_source,
                        "dist_end": dist_end,
                        "mapq": mapq,
                        "read_name": qname,
                        "spot": spot_value,
                        "is_reverse": bool(flag & 16),
                        "fragment_reverse": _fragment_reverse_from_flag(flag),
                    }
                    umi_key_tuple = None
                    if umi_tag is not None:
                        umi_key = umi_value
                        if umi_key in {"", "*"}:
                            umi_key = f"NO_UMI:{qname}"
                        if cell_tag is not None:
                            cell_key = cell_value if cell_value not in {"", "*"} else "NO_CELL"
                            umi_key_tuple = (cell_key, umi_key)
                        else:
                            umi_key_tuple = (umi_key,)
                    observations = observations_by_index[idx]
                    if pair_key is not None and ref_pos0 >= mate_start0:
                        paired_indices.add(idx)
                        observation.update(_base=base, _mate=mate_number, _overlap_qname=overlap_qname)
                        previous = pending_pairs[idx].get(pair_key)
                        if previous is not None and previous[0] != mate_number:
                            slot = previous[1]
                            previous_obs = observations[slot]
                            chosen = _paired_consensus_observation(previous_obs, observation)
                            observations[slot] = chosen
                            if umi_tag is not None and chosen is observation:
                                umi_keys_by_index[idx][slot] = umi_key_tuple
                            del pending_pairs[idx][pair_key]
                            continue
                        if len(observations) < int(max_depth):
                            if previous is None:
                                pending_pairs[idx][pair_key] = (mate_number, len(observations))
                        else:
                            depth_truncated_by_index[idx] = True
                            continue
                    elif len(observations) >= int(max_depth):
                        depth_truncated_by_index[idx] = True
                        continue
                    observations.append(observation)
                    if umi_tag is not None:
                        umi_keys_by_index[idx].append(umi_key_tuple)
                    if len(observations_by_index[idx]) >= int(max_depth):
                        depth_truncated_by_index[idx] = True
                        # Paired indices stay active so mates of admitted fragments still resolve.
                        if idx not in paired_indices:
                            active.discard(idx)
                if not active:
                    proc.terminate()
                    break
            if not active:
                break
        stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        return_code = proc.wait()
        if return_code not in {0, -15}:
            raise RuntimeError(f"samtools view failed with code {return_code}: {stderr_text.strip()}")
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        try:
            os.remove(bed_path)
        except FileNotFoundError:
            pass
    rows: dict[int, dict[str, Any]] = {}
    for idx, variant, _contig in chunk:
        observations = observations_by_index.get(idx, [])
        if idx in paired_indices:
            if umi_tag is not None:
                umi_keys_by_index[idx] = [key for obs, key in zip(observations, umi_keys_by_index[idx]) if obs is not None]
            observations = [obs for obs in observations if obs is not None]
        if umi_tag is not None:
            observations = _collapse_to_umi_observations(observations, umi_keys_by_index.get(idx, []))
        rows[idx] = _calculate_variant_qc_row(
            variant=variant,
            observations=observations,
            pre_reason="",
            evaluate_nm=evaluate_nm,
            qmean_threshold=qmean_threshold,
            mismatch_p_threshold=mismatch_p_threshold,
            mismatch_median_diff_threshold=mismatch_median_diff_threshold,
            distance_p_threshold=distance_p_threshold,
            alt_near_distance_threshold=alt_near_distance_threshold,
            wt_alt_distance_diff_threshold=wt_alt_distance_diff_threshold,
            min_test_n=min_test_n,
            subsample_frac=subsample_frac,
            depth_truncated=depth_truncated_by_index.get(idx, False),
            ffpe_filter_mode=ffpe_filter_mode,
            strip_exclude=strip_exclude,
            spot_axis_map=spot_axis_map,
            umi_mode=umi_tag is not None,
            umi_tag=umi_tag,
            cell_tag=cell_tag,
        )
    return rows


def _calculate_variant_qc_row(
    variant: Variant,
    observations: list[dict[str, Any]],
    pre_reason: str,
    qmean_threshold: float,
    mismatch_p_threshold: float,
    mismatch_median_diff_threshold: float,
    distance_p_threshold: float,
    alt_near_distance_threshold: float,
    wt_alt_distance_diff_threshold: float,
    min_test_n: int,
    umi_mode: bool,
    umi_tag: Optional[str],
    cell_tag: Optional[str],
    subsample_frac: float = defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC,
    depth_truncated: bool = False,
    ffpe_filter_mode: str = "none",
    strip_exclude: bool = False,
    spot_axis_map: Optional[Mapping[str, tuple[str, str]]] = None,
    evaluate_nm: bool = True,
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []

    if pre_reason == "NON_SNV":
        warnings.append("NON_SNV_SKIPPED")
        if abs(len(variant.ref) - len(variant.alt)) > 2:
            reasons.append("indel_edit_depth_gt_2")
    elif pre_reason:
        reasons.append(pre_reason)
    if observations and any(bool(obs.get("dist_end_approx", False)) for obs in observations):
        warnings.append("READ_END_DISTANCE_APPROX_FROM_SAMTOOLS_MPILEUP")
    alt_obs = [obs for obs in observations if obs["allele"] == "ALT"]
    wt_obs = [obs for obs in observations if obs["allele"] == "WT"]
    n_total = len(observations)
    n_alt = len(alt_obs)
    n_wt = len(wt_obs)
    nm_missing = sum(not _nm_observation_valid(obs) for obs in observations)
    nm_source = _nm_source(observations)
    nm_alt_valid = sum(_nm_observation_valid(obs) for obs in alt_obs)
    nm_wt_valid = sum(_nm_observation_valid(obs) for obs in wt_obs)

    is_subsampled = 0.0 < float(subsample_frac) < 1.0

    if n_total == 0 and not pre_reason:
        if is_subsampled:
            warnings.append("NO_COVERAGE_IN_QC_SAMPLE")
        else:
            reasons.append("NO_COVERAGE")
    if n_alt == 0 and not pre_reason:
        if is_subsampled:
            warnings.append("NO_ALT_SUPPORT_IN_QC_SAMPLE")
        elif depth_truncated:
            warnings.append("NO_ALT_SUPPORT_WITHIN_MAX_DEPTH")
        else:
            reasons.append("NO_ALT_SUPPORT")
    if n_alt < min_test_n or n_wt < min_test_n:
        warnings.append("INSUFFICIENT_ALT_OR_WT_FOR_BIAS_TEST")
    alt_baseq = [obs["baseq"] for obs in alt_obs]
    alt_dist_end = [obs["dist_end"] for obs in alt_obs]
    wt_dist_end = [obs["dist_end"] for obs in wt_obs]

    qmean = _mean(alt_baseq)

    median_alt_dist_end = _median(alt_dist_end)
    median_wt_dist_end = _median(wt_dist_end)
    read_end_median_diff = (
        median_wt_dist_end - median_alt_dist_end
        if not _is_nan(median_wt_dist_end) and not _is_nan(median_alt_dist_end)
        else math.nan
    )
    p_distance_to_nearest_end = _mannwhitneyu_pvalue(
        alt_values=alt_dist_end,
        wt_values=wt_dist_end,
        alternative="less",
        min_n=min_test_n,
    )

    low_bq_fail = n_alt > 0 and not _is_nan(qmean) and qmean <= qmean_threshold
    read_end_bias = (
        not _is_nan(p_distance_to_nearest_end)
        and p_distance_to_nearest_end <= distance_p_threshold
        and not _is_nan(median_alt_dist_end)
        and median_alt_dist_end <= alt_near_distance_threshold
        and not _is_nan(read_end_median_diff)
        and read_end_median_diff >= wt_alt_distance_diff_threshold
    )

    if low_bq_fail:
        reasons.append("FAIL_LOW_BQ")
    if read_end_bias:
        reasons.append("FAIL_READ_END_BIAS")
    ffpe_verdict = "NA"
    ffpe_vaf = math.nan
    ffpe_alt_depth = n_alt
    ffpe_strand_ratio = math.nan
    if ffpe_filter_mode != "none":
        ffpe_verdict, ffpe_vaf, ffpe_alt_depth, ffpe_strand_ratio = _ffpe_metrics(
            variant=variant,
            alt_obs=alt_obs,
            wt_obs=wt_obs,
            mode=ffpe_filter_mode,
        )
        if ffpe_verdict == "FFPE_ARTIFACT":
            reasons.append("FAIL_FFPE_ARTIFACT")
    dbit_filter = "NA"
    strp_include = math.nan
    alt_axis_ratio = math.nan
    alt_short_axis_fraction = math.nan
    alt_x_position_number = math.nan
    alt_y_position_number = math.nan
    wt_x_position_number = math.nan
    wt_y_position_number = math.nan
    if strip_exclude:
        (
            dbit_filter,
            strp_include,
            alt_axis_ratio,
            alt_short_axis_fraction,
            alt_x_position_number,
            alt_y_position_number,
            wt_x_position_number,
            wt_y_position_number,
            _n_alt_position,
        ) = _strip_exclude_metrics(
            alt_obs=alt_obs,
            wt_obs=wt_obs,
            spot_axis_map=spot_axis_map or {},
        )
        if dbit_filter == "DBIT_STRIP":
            reasons.append("FAIL_DBIT_STRIP")
    # NM is evaluated last so variants failing another gate never trigger NM resolution.
    mismatches_p = mismatch_median_diff = math.nan
    if reasons:
        mismatch_test_status = "SKIPPED_OTHER_QC"
    elif pre_reason == "NON_SNV":
        mismatch_test_status = "SKIPPED_NON_SNV"
    elif not evaluate_nm:
        mismatch_test_status = "PENDING_NM"
    else:
        if any(obs.get("nm_metric_source") in {"fragment", "mixed"} for obs in observations):
            warnings.append("NM_FRAGMENT_FALLBACK")
        if nm_missing:
            reasons.append("FAIL_MISSING_NM")
            warnings.append("PREPARE_VERIFIED_QC_NM_TAGS")
            mismatch_test_status = "MISSING_METRIC"
        else:
            alt_nm_adj = [obs["nm_adj"] for obs in alt_obs]
            wt_nm = [obs["nm_adj"] for obs in wt_obs]
            median_alt_nm_adj, median_wt_nm = _median(alt_nm_adj), _median(wt_nm)
            mismatch_median_diff = (
                median_alt_nm_adj - median_wt_nm
                if not _is_nan(median_alt_nm_adj) and not _is_nan(median_wt_nm)
                else math.nan
            )
            mismatches_p = _mannwhitneyu_pvalue(
                alt_values=alt_nm_adj, wt_values=wt_nm,
                alternative="greater", min_n=min_test_n,
            )
            mismatch_test_status = (
                "NOT_TESTABLE" if _is_nan(mismatches_p) or _is_nan(mismatch_median_diff)
                else "TESTED"
            )
            if (not _is_nan(mismatches_p) and mismatches_p <= mismatch_p_threshold
                    and not _is_nan(mismatch_median_diff)
                    and mismatch_median_diff >= mismatch_median_diff_threshold):
                reasons.append("FAIL_MISMATCH_BIAS")
    status = "PASS" if not reasons else "FAIL"

    return {
        "chrom": variant.chrom,
        "pos": variant.pos,
        "ref": variant.ref,
        "alt": variant.alt,
        "variant_id": variant.variant_id or f"{variant.chrom}:{variant.pos}:{variant.ref}:{variant.alt}",
        "status": status,
        "filter_reasons": ";".join(reasons) if reasons else "PASS",
        "warnings": ";".join(warnings),
        "QMean": qmean,
        "diff_mismatch": mismatch_median_diff,
        "p_mismatches": mismatches_p,
        "median_ALT_dist2end": median_alt_dist_end,
        "diff_dist2end": read_end_median_diff,
        "p_dist2end": p_distance_to_nearest_end,
        "ffpe_filter": ffpe_verdict,
        "ffpe_vaf": ffpe_vaf,
        "ffpe_alt_depth": ffpe_alt_depth,
        "ffpe_strand_ratio": ffpe_strand_ratio,
        "dbit_filter": dbit_filter,
        "dbit_strp_include": strp_include,
        "dbit_alt_axis_ratio": alt_axis_ratio,
        "dbit_alt_short_axis_fraction": alt_short_axis_fraction,
        "dbit_alt_x_position_number": alt_x_position_number,
        "dbit_alt_y_position_number": alt_y_position_number,
        "dbit_wt_x_position_number": wt_x_position_number,
        "dbit_wt_y_position_number": wt_y_position_number,
        "dbit_n_alt_position": _n_alt_position if strip_exclude else math.nan,
        "nm_metric_source": nm_source,
        "nm_alt_valid": nm_alt_valid,
        "nm_wt_valid": nm_wt_valid,
        "nm_missing_observations": nm_missing,
        "nm_curated_observations": sum(obs.get("nm_metric_source") == "curated" for obs in observations),
        "nm_original_observations": sum(obs.get("nm_metric_source") == "original" for obs in observations),
        "nm_fragment_observations": sum(obs.get("nm_metric_source") in {"fragment", "mixed"} for obs in observations),
        "mismatch_test_status": mismatch_test_status,
        "nm_evidence_scope": "not_evaluated",
    }


def filter_rna_variant_quality(
    variants: Union[str, Iterable[Any]],
    bam_path: str,
    *,
    samtools: str = "samtools",
    threads: int = defaults.STANDALONE_THREADS,
    chunk_size: int = defaults.RNA_VARIANT_QC_CHUNK_SIZE,
    tmp_dir: Optional[str] = None,
    subsample_frac: float = defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC,
    subsample_seed: int = defaults.QC_STANDALONE_SUBSAMPLE_SEED,
    umi_tag: Optional[str] = None,
    cell_tag: Optional[str] = None,
    min_mapq: int = 0,
    qmean_threshold: float = defaults.QC_QMEAN_THRESHOLD,
    mismatch_p_threshold: float = defaults.QC_MISMATCH_P_THRESHOLD,
    mismatch_median_diff_threshold: float = defaults.QC_MISMATCH_MEDIAN_DIFF_THRESHOLD,
    distance_p_threshold: float = defaults.QC_DISTANCE_P_THRESHOLD,
    alt_near_distance_threshold: float = defaults.QC_ALT_NEAR_DISTANCE_THRESHOLD,
    wt_alt_distance_diff_threshold: float = defaults.QC_WT_ALT_DISTANCE_DIFF_THRESHOLD,
    min_test_n: int = defaults.QC_MIN_TEST_N,
    boundary_cap: int = defaults.QC_BOUNDARY_CAP,
    skip_duplicates: bool = True,
    ignore_overlaps: bool = True,
    max_depth: int = defaults.RNA_VARIANT_QC_MAX_DEPTH,
    sample_desc: Optional[str] = None,
    ffpe_filter_mode: str = "none",
    strip_exclude: bool = False,
    spot_meta_tsv: Optional[str] = None,
    samtools_workers: int = 0,
    include_secondary: bool = False,
    read_name_rewrite: str = "none",
    original_bam_path: Optional[str] = None,
    reference_fasta: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run other QC first, then existing or missing-only NM on the curated BAM.

    original_bam_path is accepted for compatibility and is never read.
    """
    options = dict(locals())
    for name in ("variants", "bam_path", "original_bam_path", "reference_fasta"):
        options.pop(name)
    variant_list = load_variants(variants)
    rows = _filter_rna_variant_quality_pass(
        variant_list, bam_path, evaluate_nm=False, **options,
    )
    pending = [i for i, (variant, row) in enumerate(zip(variant_list, rows))
               if row["status"] == "PASS" and len(variant.ref) == len(variant.alt) == 1
               and not str(variant.variant_id or "").strip().startswith("mm_")]
    if not pending:
        return rows
    complete = [i for i in pending if rows[i]["nm_missing_observations"] == 0]
    missing = [i for i in pending if rows[i]["nm_missing_observations"] != 0]
    nm_fields = {"diff_mismatch", "p_mismatches", *NM_PROVENANCE_COLUMNS}
    nm_warnings = {"PREPARE_VERIFIED_QC_NM_TAGS"}

    def merge_nm(indices, resolved, scope):
        if len(resolved) != len(indices):
            raise RuntimeError("NM evaluation did not return every selected variant")
        for i, result in zip(indices, resolved):
            original = rows[i]
            if result["variant_id"] != original["variant_id"]:
                raise RuntimeError("NM evaluation changed variant order or identity")
            if result["mismatch_test_status"] in {"PENDING_NM", "SKIPPED_OTHER_QC"}:
                raise RuntimeError("NM evaluation did not finish the requested final gate")
            reasons = [reason for reason in str(result["filter_reasons"]).split(";")
                       if reason in {"FAIL_MISMATCH_BIAS", "FAIL_MISSING_NM"}]
            warnings = list(filter(None, str(original.get("warnings", "")).split(";")))
            warnings.extend(w for w in str(result.get("warnings", "")).split(";")
                            if w in nm_warnings and w not in warnings)
            if scope != "curated_existing" and result["mismatch_test_status"] == "NOT_TESTABLE":
                warnings.append("NM_INSUFFICIENT_ALT_OR_WT_FOR_BIAS_TEST")
            # The subset retains the same curated observations for every QC gate.
            original.update({key: result[key] for key in nm_fields if key in result})
            original.update(status="FAIL" if reasons else "PASS",
                            filter_reasons=";".join(reasons) if reasons else "PASS",
                            warnings=";".join(dict.fromkeys(warnings)), nm_evidence_scope=scope)
    if complete:
        selected = [variant_list[i] for i in complete]
        resolved = _filter_rna_variant_quality_pass(
            selected, bam_path, evaluate_nm=True, **options,
        )
        merge_nm(complete, resolved, "curated_existing")
    if missing:
        from candidate_nm import prepare_variant_nm_bam
        selected = [variant_list[i] for i in missing]
        with prepare_variant_nm_bam(
            bam_path, selected,
            reference_fasta=reference_fasta, samtools=samtools, threads=max(int(threads), 1),
            tmp_dir=tmp_dir, read_name_rewrite=read_name_rewrite,
            cache_dir=str(Path(bam_path).absolute().parent / ".nm_cache"),
        ) as scoped_bam:
            source = json.loads(Path(str(scoped_bam) + ".nm_provenance.json").read_text())
            distribution_source = source["distribution_source"]
            if distribution_source != "curated":
                raise RuntimeError("NM must use the curated BAM")
            resolved = _filter_rna_variant_quality_pass(
                selected, str(scoped_bam), evaluate_nm=True, **options,
            )
        merge_nm(missing, resolved, "curated_missing_calculated")
    return rows


def _filter_rna_variant_quality_pass(
    variants: Union[str, Iterable[Any]],
    bam_path: str,
    *,
    samtools: str = "samtools",
    threads: int = defaults.STANDALONE_THREADS,
    chunk_size: int = defaults.RNA_VARIANT_QC_CHUNK_SIZE,
    tmp_dir: Optional[str] = None,
    subsample_frac: float = defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC,
    subsample_seed: int = defaults.QC_STANDALONE_SUBSAMPLE_SEED,
    umi_tag: Optional[str] = None,
    cell_tag: Optional[str] = None,
    min_mapq: int = 0,
    qmean_threshold: float = defaults.QC_QMEAN_THRESHOLD,
    mismatch_p_threshold: float = defaults.QC_MISMATCH_P_THRESHOLD,
    mismatch_median_diff_threshold: float = defaults.QC_MISMATCH_MEDIAN_DIFF_THRESHOLD,
    distance_p_threshold: float = defaults.QC_DISTANCE_P_THRESHOLD,
    alt_near_distance_threshold: float = defaults.QC_ALT_NEAR_DISTANCE_THRESHOLD,
    wt_alt_distance_diff_threshold: float = defaults.QC_WT_ALT_DISTANCE_DIFF_THRESHOLD,
    min_test_n: int = defaults.QC_MIN_TEST_N,
    boundary_cap: int = defaults.QC_BOUNDARY_CAP,
    skip_duplicates: bool = True,
    ignore_overlaps: bool = True,
    max_depth: int = defaults.RNA_VARIANT_QC_MAX_DEPTH,
    sample_desc: Optional[str] = None,
    ffpe_filter_mode: str = "none",
    strip_exclude: bool = False,
    spot_meta_tsv: Optional[str] = None,
    samtools_workers: int = 0,
    include_secondary: bool = False,
    read_name_rewrite: str = "none",
    evaluate_nm: bool = True,
) -> list[dict[str, Any]]:
    """
    Run RNA variant-level quality filtering and return one dictionary per variant.

    Parameters are intentionally exposed so the thresholds can be adjusted for
    different RNA-seq/ST protocols.
    """
    samtools = _ensure_samtools(samtools)
    if read_name_rewrite not in {"none", "tenx-cb", "xy-tags"}:
        raise ValueError("read_name_rewrite must be one of: none, tenx-cb, xy-tags")
    threads = max(int(threads), 1)
    samtools_workers = max(int(samtools_workers), 0)
    sample_desc_set = _parse_sample_desc(sample_desc)
    if "ffpe" in sample_desc_set and ffpe_filter_mode == "none":
        ffpe_filter_mode = "stranded"
    if "dbit" in sample_desc_set:
        strip_exclude = True
    if ffpe_filter_mode not in {"none", "unstranded", "stranded"}:
        raise ValueError("ffpe_filter_mode must be one of: none, unstranded, stranded")
    spot_axis_map = load_spot_axis_map(spot_meta_tsv) if strip_exclude else {}
    _ensure_bam_index_samtools(bam_path, samtools, threads)
    bam_refs = _load_bam_references_samtools(bam_path, samtools)
    variant_list = load_variants(variants)
    row_by_index: dict[int, dict[str, Any]] = {}
    mpileup_items: list[tuple[int, Variant, str]] = []

    for idx, variant in enumerate(variant_list):
        if str(variant.variant_id or "").strip().startswith("mm_"):
            row_by_index[idx] = _mm_lineage_pass_row(variant)
            continue
        contig = _resolve_contig_from_refs(bam_refs, variant.chrom)
        if contig is None:
            row_by_index[idx] = _calculate_variant_qc_row(
                variant=variant,
                observations=[],
                evaluate_nm=evaluate_nm,
                pre_reason="CONTIG_NOT_FOUND",
                qmean_threshold=qmean_threshold,
                mismatch_p_threshold=mismatch_p_threshold,
                mismatch_median_diff_threshold=mismatch_median_diff_threshold,
                distance_p_threshold=distance_p_threshold,
                alt_near_distance_threshold=alt_near_distance_threshold,
                wt_alt_distance_diff_threshold=wt_alt_distance_diff_threshold,
                min_test_n=min_test_n,
                umi_mode=umi_tag is not None,
                umi_tag=umi_tag,
                cell_tag=cell_tag,
            )
            continue
        if len(variant.ref) != 1 or len(variant.alt) != 1:
            row_by_index[idx] = _calculate_variant_qc_row(
                variant=variant,
                observations=[],
                evaluate_nm=evaluate_nm,
                pre_reason="NON_SNV",
                qmean_threshold=qmean_threshold,
                mismatch_p_threshold=mismatch_p_threshold,
                mismatch_median_diff_threshold=mismatch_median_diff_threshold,
                distance_p_threshold=distance_p_threshold,
                alt_near_distance_threshold=alt_near_distance_threshold,
                wt_alt_distance_diff_threshold=wt_alt_distance_diff_threshold,
                min_test_n=min_test_n,
                umi_mode=umi_tag is not None,
                umi_tag=umi_tag,
                cell_tag=cell_tag,
            )
            continue
        mpileup_items.append((idx, variant, contig))
    base_tmp_dir = tmp_dir or tempfile.gettempdir()
    Path(base_tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spvar_rna_qc.", dir=base_tmp_dir) as work_dir:
        mpileup_items.sort(key=_variant_chunk_sort_key)
        chunks = _chunked_by_size(mpileup_items, chunk_size)
        if len(chunks) <= 1:
            view_threads = max(int(threads) - 1, 0)
            for chunk in chunks:
                row_by_index.update(
                    _run_samtools_view_chunk(
                        chunk=chunk,
                        bam_path=bam_path,
                        samtools=samtools,
                        view_threads=view_threads,
                        tmp_dir=work_dir,
                        umi_tag=umi_tag,
                        cell_tag=cell_tag,
                        min_mapq=min_mapq,
                        qmean_threshold=qmean_threshold,
                        mismatch_p_threshold=mismatch_p_threshold,
                        mismatch_median_diff_threshold=mismatch_median_diff_threshold,
                        distance_p_threshold=distance_p_threshold,
                        alt_near_distance_threshold=alt_near_distance_threshold,
                        wt_alt_distance_diff_threshold=wt_alt_distance_diff_threshold,
                        min_test_n=min_test_n,
                        boundary_cap=boundary_cap,
                        skip_duplicates=skip_duplicates,
                        ignore_overlaps=ignore_overlaps,
                        max_depth=max_depth,
                        subsample_frac=subsample_frac,
                        subsample_seed=subsample_seed,
                        ffpe_filter_mode=ffpe_filter_mode,
                        strip_exclude=strip_exclude,
                        spot_axis_map=spot_axis_map,
                        include_secondary=include_secondary,
                        read_name_rewrite=read_name_rewrite,
                        evaluate_nm=evaluate_nm,
                    )
                )
        else:
            if samtools_workers > 0:
                worker_count = min(samtools_workers, len(chunks), int(threads))
            else:
                worker_count = min(len(chunks), max(int(math.sqrt(int(threads))), 1))
            view_threads = max((int(threads) - worker_count) // worker_count, 0)
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        _run_samtools_view_chunk,
                        chunk=chunk,
                        bam_path=bam_path,
                        samtools=samtools,
                        view_threads=view_threads,
                        tmp_dir=work_dir,
                        umi_tag=umi_tag,
                        cell_tag=cell_tag,
                        min_mapq=min_mapq,
                        qmean_threshold=qmean_threshold,
                        mismatch_p_threshold=mismatch_p_threshold,
                        mismatch_median_diff_threshold=mismatch_median_diff_threshold,
                        distance_p_threshold=distance_p_threshold,
                        alt_near_distance_threshold=alt_near_distance_threshold,
                        wt_alt_distance_diff_threshold=wt_alt_distance_diff_threshold,
                        min_test_n=min_test_n,
                        boundary_cap=boundary_cap,
                        skip_duplicates=skip_duplicates,
                        ignore_overlaps=ignore_overlaps,
                        max_depth=max_depth,
                        subsample_frac=subsample_frac,
                        subsample_seed=subsample_seed,
                        ffpe_filter_mode=ffpe_filter_mode,
                        strip_exclude=strip_exclude,
                        spot_axis_map=spot_axis_map,
                        include_secondary=include_secondary,
                        read_name_rewrite=read_name_rewrite,
                        evaluate_nm=evaluate_nm,
                    )
                    for chunk in chunks
                ]
                for future in as_completed(futures):
                    row_by_index.update(future.result())
    rows = [row_by_index[i] for i in range(len(variant_list))]
    missing_rows = sum("FAIL_MISSING_NM" in row.get("filter_reasons", "") for row in rows)
    if missing_rows:
        print(f"[WARN] {missing_rows} variants have FAIL_MISSING_NM. {NM_PREPARATION_HELP}", file=sys.stderr)
    fallback_rows = sum("NM_FRAGMENT_FALLBACK" in row.get("warnings", "") for row in rows)
    if fallback_rows:
        print(f"[WARN] {fallback_rows} variants use fragment NM fallback; original full-alignment "
              "QC metric is unavailable for some selected reads.", file=sys.stderr)
    return rows


def _mm_lineage_pass_row(variant: Variant) -> dict[str, Any]:
    raw_variant_id = str(variant.variant_id or "").strip()
    out_variant = variant
    if raw_variant_id.startswith("mm_"):
        try:
            parsed = _parse_variant_text(raw_variant_id[3:], 1)
            out_variant = Variant(
                chrom=parsed.chrom,
                pos=parsed.pos,
                ref=parsed.ref,
                alt=parsed.alt,
                variant_id=raw_variant_id,
            )
        except Exception:
            out_variant = variant
    return {
        "chrom": out_variant.chrom,
        "pos": out_variant.pos,
        "ref": out_variant.ref,
        "alt": out_variant.alt,
        "variant_id": raw_variant_id or out_variant.variant_id,
        "status": "PASS",
        "filter_reasons": "PASS",
        "warnings": "",
        "QMean": math.nan,
        "diff_mismatch": math.nan,
        "p_mismatches": math.nan,
        "median_ALT_dist2end": math.nan,
        "diff_dist2end": math.nan,
        "p_dist2end": math.nan,
        "nm_metric_source": "missing",
        "nm_alt_valid": 0,
        "nm_wt_valid": 0,
        "nm_missing_observations": 0,
        "nm_curated_observations": 0,
        "nm_original_observations": 0,
        "nm_fragment_observations": 0,
        "mismatch_test_status": "SKIPPED_MM",
        "nm_evidence_scope": "skipped_mm",
    }


OUTPUT_COLUMNS = [
    "chrom",
    "pos",
    "ref",
    "alt",
    "variant_id",
    "status",
    "filter_reasons",
    "warnings",
    "QMean",
    "diff_mismatch",
    "p_mismatches",
    "median_ALT_dist2end",
    "diff_dist2end",
    "p_dist2end",
    "ffpe_filter",
    "ffpe_vaf",
    "ffpe_alt_depth",
    "ffpe_strand_ratio",
    "dbit_filter",
    "dbit_strp_include",
    "dbit_alt_axis_ratio",
    "dbit_alt_short_axis_fraction",
    "dbit_alt_x_position_number",
    "dbit_alt_y_position_number",
    "dbit_wt_x_position_number",
    "dbit_wt_y_position_number",
    "dbit_n_alt_position",
] + NM_PROVENANCE_COLUMNS

MANIFEST_OUTPUT_COLUMNS = [
    "variant_id",
    "rank_spatial",
    "rank_vafrank",
    "status",
    "QMean",
    "diff_mismatch",
    "p_mismatches",
    "median_ALT_dist2end",
    "diff_dist2end",
    "p_dist2end",
    "statistic_spatial",
    "statistic_embed",
    "mm_ranking",
] + ["warnings"] + NM_PROVENANCE_COLUMNS


def _manifest_status_reasons(value: object) -> list[str]:
    text = str(value).strip()
    if text == "" or text.upper() == "PASS":
        return []
    return [item.strip() for item in text.replace(",", ";").split(";") if item.strip()]


def _append_manifest_reasons(out: list[str], value: object) -> None:
    for reason in _manifest_status_reasons(value):
        if reason not in out:
            out.append(reason)


def load_qc_manifest_metadata(path: str) -> dict[str, dict[str, str]]:
    if not path or not os.path.exists(path) or _looks_like_vcf_path(path):
        return {}
    with _open_text_maybe_gzip(path) as handle:
        lines = (line for line in handle if not line.startswith("##") and line.strip())
        reader = csv.DictReader(lines, delimiter="\t")
        fieldnames = reader.fieldnames or []
        field_by_lower = {str(name).lower().lstrip("#"): name for name in fieldnames}
        variant_field = field_by_lower.get("variant_id") or field_by_lower.get("variant")
        if variant_field is None:
            return {}
        metadata_cols = [
            "rank_spatial",
            "rank_vafrank",
            "status",
            "statistic_spatial",
            "statistic_embed",
            "mm_ranking",
        ]
        if not any(name in field_by_lower for name in metadata_cols):
            return {}
        metadata: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            variant_text = str(row.get(variant_field, "")).strip()
            if not variant_text:
                continue
            try:
                variant = _parse_variant_text(variant_text, line_number)
                variant_id = variant.variant_id
            except Exception:
                variant_id = variant_text
            metadata[variant_id] = {
                name: str(row.get(field_by_lower[name], "")).strip()
                for name in metadata_cols
                if name in field_by_lower
            }
    return metadata


def write_qc_manifest_tsv(
    rows: list[dict[str, Any]],
    metadata: Mapping[str, Mapping[str, str]],
    output_path: str,
) -> tuple[int, int]:
    n_pass = 0
    n_fail = 0
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_OUTPUT_COLUMNS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            variant_id = str(row.get("variant_id", ""))
            meta = metadata.get(variant_id, {})
            reasons: list[str] = []
            _append_manifest_reasons(reasons, meta.get("status", ""))
            if str(row.get("status", "")).strip().upper() != "PASS":
                _append_manifest_reasons(reasons, row.get("filter_reasons", row.get("status", "")))
            status = ";".join(reasons) if reasons else "PASS"
            if status == "PASS":
                n_pass += 1
            else:
                n_fail += 1
            out_row = {
                "variant_id": variant_id,
                "rank_spatial": meta.get("rank_spatial", ""),
                "rank_vafrank": meta.get("rank_vafrank", ""),
                "status": status,
                "QMean": _fmt(row.get("QMean")),
                "diff_mismatch": _fmt(row.get("diff_mismatch")),
                "p_mismatches": _fmt(row.get("p_mismatches")),
                "median_ALT_dist2end": _fmt(row.get("median_ALT_dist2end")),
                "diff_dist2end": _fmt(row.get("diff_dist2end")),
                "p_dist2end": _fmt(row.get("p_dist2end")),
                "statistic_spatial": meta.get("statistic_spatial", ""),
                "statistic_embed": meta.get("statistic_embed", ""),
                "mm_ranking": meta.get("mm_ranking", ""),
                "warnings": row.get("warnings", ""),
                **{key: _fmt(row.get(key)) for key in NM_PROVENANCE_COLUMNS},
            }
            writer.writerow(out_row)
    return n_pass, n_fail


def write_tsv(rows: list[dict[str, Any]], output_path: str) -> None:
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _fmt(row.get(column)) for column in OUTPUT_COLUMNS})


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply RNA variant-level quality filters to SNV candidates from VCF/list and BAM."
    )

    parser.add_argument("--variants", required=True, help="Input VCF/BCF or variant table.")
    parser.add_argument("--bam", required=True, help="Coordinate-sorted and indexed curated BAM file.")
    parser.add_argument("--original-bam", default=None, help="Deprecated compatibility option; QC always uses --bam (curated).")
    parser.add_argument("--reference-fasta", default=None, help="Matching indexed reference, needed only when selected reads lack NM.")
    parser.add_argument("--output", required=True, help="Output TSV file.")
    parser.add_argument("--samtools", default="samtools", help="samtools executable path/name.")
    parser.add_argument("--threads", type=int, default=defaults.STANDALONE_THREADS, help="Total thread budget for samtools view workers.")
    parser.add_argument(
        "--samtools-workers",
        type=int,
        default=0,
        help="samtools view worker processes. 0 auto-balances worker count and samtools -@ threads.",
    )
    parser.add_argument("--chunk-size", type=int, default=defaults.RNA_VARIANT_QC_CHUNK_SIZE, help="Variants per samtools worker chunk.")
    parser.add_argument("--tmp-dir", default=None, help="Temporary directory for per-worker position lists.")
    parser.add_argument("--subsample-frac", type=float, default=defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC, help="samtools view subsampling fraction.")
    parser.add_argument("--subsample-seed", type=int, default=defaults.env_seed(), help="samtools view subsampling seed.")
    parser.add_argument(
        "--sample-desc",
        "--sample_desc",
        default="",
        help="Comma-separated sample descriptors: ffpe, dbit, liquidtumor. dbit enables --strip-exclude.",
    )

    parser.add_argument("--umi-tag", default=None, help="Optional UMI tag, for example UB or RX.")
    parser.add_argument("--cell-tag", default=None, help="Optional cell/spot barcode tag, for example CB.")
    parser.add_argument("--min-mapq", type=int, default=0, help="Minimum read MAPQ before observation collection.")
    parser.add_argument("--include-secondary", action="store_true",
                        help="Keep secondary alignments already accepted by upstream BAM curation; do not use on uncurated raw BAMs.")
    parser.add_argument("--read-name-rewrite", choices=["none", "tenx-cb", "xy-tags"], default="none",
                        help="Mirror the matrix BAM's paired-end name rewrite for identical overlap tie-breaking.")
    parser.add_argument("--qmean-threshold", type=float, default=defaults.QC_QMEAN_THRESHOLD)
    parser.add_argument("--mismatch-p-threshold", type=float, default=defaults.QC_MISMATCH_P_THRESHOLD)
    parser.add_argument("--mismatch-median-diff-threshold", type=float, default=defaults.QC_MISMATCH_MEDIAN_DIFF_THRESHOLD)
    parser.add_argument("--distance-p-threshold", type=float, default=defaults.QC_DISTANCE_P_THRESHOLD)
    parser.add_argument("--alt-near-distance-threshold", type=float, default=defaults.QC_ALT_NEAR_DISTANCE_THRESHOLD)
    parser.add_argument("--wt-alt-distance-diff-threshold", type=float, default=defaults.QC_WT_ALT_DISTANCE_DIFF_THRESHOLD)
    parser.add_argument("--min-test-n", type=int, default=defaults.QC_MIN_TEST_N)
    parser.add_argument("--boundary-cap", type=int, default=defaults.QC_BOUNDARY_CAP)
    parser.add_argument("--max-depth", type=int, default=defaults.RNA_VARIANT_QC_MAX_DEPTH)
    parser.add_argument("--spot-meta-tsv", default=None, help="Spot metadata TSV used by --strip-exclude.")
    parser.add_argument(
        "--ffpe-filter",
        "--ffpe_filter",
        choices=["none", "unstranded", "stranded"],
        default=defaults.FFPE_FILTER_MODE,
        help="Optional FFPE artifact filter. --sample-desc ffpe defaults this to stranded.",
    )
    parser.add_argument(
        "--strip-exclude",
        "--strip_exclude",
        action="store_true",
        help="Enable DBiT strip artifact filtering for ALT-supporting spots.",
    )

    parser.add_argument(
        "--include-duplicates",
        action="store_true",
        help="Include duplicate-marked reads. By default duplicates are skipped.",
    )
    parser.add_argument(
        "--do-not-ignore-overlaps",
        action="store_true",
        help="Count both mates independently at overlapping candidate bases (default: one fragment observation).",
    )

    return parser


def make_qc_context(bam_path: str, **options: Any) -> dict[str, Any]:
    """Record effective QC settings, independent of stage and execution parallelism."""
    bound = inspect.signature(filter_rna_variant_quality).bind([], str(bam_path), **options)
    bound.apply_defaults()
    config = dict(bound.arguments)
    sample_desc = _parse_sample_desc(config.pop("sample_desc"))
    if "ffpe" in sample_desc and config["ffpe_filter_mode"] == "none":
        config["ffpe_filter_mode"] = "stranded"
    config["strip_exclude"] = config["strip_exclude"] or "dbit" in sample_desc
    spot_meta = config.pop("spot_meta_tsv")
    axes = load_spot_axis_map(spot_meta) if config["strip_exclude"] else {}
    samtools = config.pop("samtools")
    for key in ("variants", "bam_path", "threads", "chunk_size", "tmp_dir", "samtools_workers"):
        config.pop(key)
    if config["subsample_frac"] >= 1.0:
        config["subsample_seed"] = None  # Not used without subsampling.
    from nm_provenance import read_nm_provenance
    provenance = read_nm_provenance(bam_path, shutil.which(samtools) or samtools)
    config.pop("original_bam_path")  # Compatibility argument; never a QC source.
    reference = config.pop("reference_fasta") or (provenance or {}).get("reference", {}).get("path")
    reference = str(reference) if reference else None
    return {
        "qc_engine_version": 6,  # All QC uses curated alignments; standard NM only.
        "bam": file_identity(bam_path),
        "nm_metric_definition": NM_METRIC_DEFINITION,
        "nm_provenance": provenance,
        "nm_reference": file_identity(reference) if reference else None,
        "nm_reference_fai_sha256": (content_digest(reference + ".fai")
                                    if reference and Path(reference + ".fai").is_file() else None),
        "nm_provenance_sha256": (content_digest(str(bam_path) + ".nm_provenance.json")
                                 if Path(str(bam_path) + ".nm_provenance.json").is_file() else None),
        "samtools": file_identity(shutil.which(samtools) or samtools),
        "statistics_backend": (getattr(sys.modules.get("scipy"), "__version__", "scipy")
                               if _scipy_mannwhitneyu is not None else "normal_approximation"),
        "settings": config,
        "strip_thresholds": [STRIP_MIN_AXIS_POSITIONS, STRIP_MAX_ALT_AXIS_RATIO,
                             STRIP_MIN_ALT_SHORT_AXIS_FRACTION],
        "spot_axes_sha256": hashlib.sha256(json.dumps(axes, sort_keys=True).encode()).hexdigest(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    manifest_metadata = load_qc_manifest_metadata(args.variants)
    qc_options = dict(
        original_bam_path=args.original_bam,
        reference_fasta=args.reference_fasta,
        samtools=args.samtools,
        threads=args.threads,
        samtools_workers=args.samtools_workers,
        chunk_size=args.chunk_size,
        tmp_dir=args.tmp_dir,
        subsample_frac=args.subsample_frac,
        subsample_seed=args.subsample_seed,
        umi_tag=args.umi_tag,
        cell_tag=args.cell_tag,
        min_mapq=args.min_mapq,
        qmean_threshold=args.qmean_threshold,
        mismatch_p_threshold=args.mismatch_p_threshold,
        mismatch_median_diff_threshold=args.mismatch_median_diff_threshold,
        distance_p_threshold=args.distance_p_threshold,
        alt_near_distance_threshold=args.alt_near_distance_threshold,
        wt_alt_distance_diff_threshold=args.wt_alt_distance_diff_threshold,
        min_test_n=args.min_test_n,
        boundary_cap=args.boundary_cap,
        skip_duplicates=not args.include_duplicates,
        include_secondary=args.include_secondary,
        read_name_rewrite=args.read_name_rewrite,
        ignore_overlaps=not args.do_not_ignore_overlaps,
        max_depth=args.max_depth,
        sample_desc=args.sample_desc,
        ffpe_filter_mode=args.ffpe_filter,
        strip_exclude=args.strip_exclude,
        spot_meta_tsv=args.spot_meta_tsv,
    )
    context = make_qc_context(args.bam, **qc_options)
    rows = filter_rna_variant_quality(variants=args.variants, bam_path=args.bam, **qc_options)
    if manifest_metadata:
        n_pass, n_fail = write_qc_manifest_tsv(rows, manifest_metadata, args.output)
    else:
        write_tsv(rows, args.output)
        n_pass = sum(1 for row in rows if row.get("status") == "PASS")
        n_fail = len(rows) - n_pass
    write_qc_context(Path(args.output), context)
    print(f"Wrote {len(rows)} variants to {args.output}", file=sys.stderr)
    print(f"PASS={n_pass} FAIL={n_fail}", file=sys.stderr)

    if any("FAIL_MISSING_NM" in row.get("filter_reasons", "") for row in rows):
        print(f"[ERROR] {NM_PREPARATION_HELP} Failed rows were written to {args.output}.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
