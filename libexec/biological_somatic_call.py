#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from spVarpy import defaults
from variant_quality_filter import filter_rna_variant_quality, make_qc_context
from qc_cache import read_qc_context, write_qc_context


MIN_LOG2OR = None
MIN_TUMOR_ALT_SPOTS = 3
MIN_BUILD_DELTA_VAF = 0.10
NORMAL_VAF_DELTA_PENALTY = 0.0
MAX_NORMAL_RNA_VAF = None
SPOT_DEPTH_CAP = 10.0
MAX_POPULATION_AF = 0.01
MIN_CLONE_SIZE = 10
# Expand from original labels once; newly assigned labels do not seed expansion.
TUMOR_CLONE_FRAC = 0.95

QC_EVIDENCE_COLUMNS = (
    "QMean",
    "diff_mismatch",
    "p_mismatches",
    "median_ALT_dist2end",
    "diff_dist2end",
    "p_dist2end",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call biological somatic variants from tumor labels, variant metrics, tree, matrix, and BAM QC."
    )
    parser.add_argument("tumor_spot_meta")
    parser.add_argument("metric_tsv")
    parser.add_argument("rna_matrix")
    parser.add_argument("nwk")
    parser.add_argument("bam")
    parser.add_argument("output_list")
    parser.add_argument(
        "--build-variant-weights", default=None,
        help="Final build weights TSV with variant and tree_admitted columns; defaults to the standard file beside the predict tree.",
    )
    parser.add_argument("--s_qc", default="", help="Comma-separated special QC gates: DBiT,FFPE.")
    parser.add_argument("--variant-quality-tsv", default=None)
    parser.add_argument("--merged-variant-quality-tsv", default=None,
                        help="Write variant_id/type for uniquely mapped RNA10/10 candidates; QC evidence is saved in a companion .details.tsv.")
    parser.add_argument("--dbit-spot-meta-tsv", default=None)
    parser.add_argument("--threads", type=int, default=defaults.STANDALONE_THREADS)
    parser.add_argument("--samtools", default="samtools")
    parser.add_argument("--original-bam", help="Deprecated compatibility option; QC uses the curated BAM only.")
    parser.add_argument("--reference-fasta", help="Matching reference for on-demand missing NM.")
    parser.add_argument("--min-energy-z", type=float, default=defaults.CALL_MIN_ENERGY_Z,
                        help="Minimum energy Z for candidates not admitted by build. Default: %(default)s.")
    parser.add_argument("--min-log2or", type=float, default=MIN_LOG2OR,
                        help="Optional additional log2 odds-ratio gate; disabled by default.")
    parser.add_argument("--min-tumor-alt-spots", type=int, default=MIN_TUMOR_ALT_SPOTS)
    parser.add_argument(
        "--min-delta-vaf", type=float, default=defaults.CALL_MIN_DELTA_VAF,
        help="Minimum tumor-minus-normal VAF for candidates not admitted by build. Default: %(default)s.",
    )
    parser.add_argument(
        "--min-build-delta-vaf", type=float, default=MIN_BUILD_DELTA_VAF,
        help="Minimum tumor-minus-normal VAF for build-admitted variants. Default: %(default)s.",
    )
    parser.add_argument(
        "--normal-vaf-delta-penalty", type=float, default=NORMAL_VAF_DELTA_PENALTY,
        help="Additional required delta VAF per unit normal-region VAF; 0 restores a fixed delta gate.",
    )
    parser.add_argument("--tumor-clone-frac", type=float, default=TUMOR_CLONE_FRAC)
    parser.add_argument("--min-clone-size", type=int, default=MIN_CLONE_SIZE)
    parser.add_argument("--no-tree-tumor-expansion", action="store_true",
                        help="Keep the input tumor/normal labels without tree-based tumor expansion.")
    parser.add_argument("--spot-depth-cap", type=float, default=SPOT_DEPTH_CAP,
                        help="Maximum depth contribution per spot; 0 disables balancing.")
    parser.add_argument("--annotated-vcf", default=None,
                        help="Population-annotated VCF; defaults to the sample's asvcf.withAF.withREDI.vcf.gz.")
    parser.add_argument("--max-population-af", type=float, default=MAX_POPULATION_AF)
    parser.add_argument("--region-labels-tsv", default=None)
    parser.add_argument(
        "--max-normal-rna-vaf",
        type=float,
        default=MAX_NORMAL_RNA_VAF,
        help="Optional upper bound on normal-region RNA VAF; disabled by default.",
    )
    parser.add_argument("--qc-max-depth", type=int, default=defaults.RNA_VARIANT_QC_MAX_DEPTH)
    parser.add_argument("--qc-chunk-size", type=int, default=defaults.RNA_VARIANT_QC_CHUNK_SIZE)
    parser.add_argument("--qc-subsample-frac", type=float, default=defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC)
    parser.add_argument("--qc-subsample-seed", type=int, default=defaults.QC_STANDALONE_SUBSAMPLE_SEED)
    parser.add_argument("--qc-read-name-rewrite", choices=("none", "tenx-cb", "xy-tags"), default="none")
    parser.add_argument(
        "--ffpe-filter",
        choices=["none", "unstranded", "stranded"],
        default=defaults.FFPE_FILTER_MODE,
    )
    args = parser.parse_args()
    for name in ("tumor_clone_frac", "max_normal_rna_vaf", "max_population_af"):
        if getattr(args, name) is not None and not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if not math.isfinite(args.spot_depth_cap) or args.spot_depth_cap < 0:
        parser.error("--spot-depth-cap must be finite and nonnegative")
    if not math.isfinite(args.min_delta_vaf) or not 0 <= args.min_delta_vaf <= 1:
        parser.error("--min-delta-vaf must be finite and in [0, 1]")
    if not math.isfinite(args.min_build_delta_vaf) or not 0 <= args.min_build_delta_vaf <= 1:
        parser.error("--min-build-delta-vaf must be finite and in [0, 1]")
    if not math.isfinite(args.normal_vaf_delta_penalty) or args.normal_vaf_delta_penalty < 0:
        parser.error("--normal-vaf-delta-penalty must be finite and nonnegative")
    if args.min_clone_size < 1 or args.min_tumor_alt_spots < 1:
        parser.error("Clone size and ALT spot count must be positive")
    return args


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", newline="")
    return path.open(newline="")


def norm_variant(value: Any) -> str:
    value = str(value).strip()
    if value.lower().startswith("chr"):
        return value[3:]
    return value


def norm_spot(value: Any) -> str:
    value = str(value).strip()
    parts = value.split("x")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return parts[0] + "_" + parts[1]
    return value


def as_float(value: Any) -> float:
    try:
        if value is None or value == "" or str(value).upper() == "NA":
            return math.nan
        return float(value)
    except ValueError:
        return math.nan


def parse_alt_wt(value: str) -> tuple[float, float]:
    """Read a matrix ALT/DP cell and return ALT and reference-supporting WT."""
    if value is None or value == "":
        return 0.0, 0.0
    parts = value.split("/")
    if len(parts) < 2:
        return 0.0, 0.0
    try:
        alt, depth = float(parts[0]), float(parts[1])
    except ValueError:
        return 0.0, 0.0
    if not math.isfinite(alt) or not math.isfinite(depth) or alt < 0 or depth <= 0:
        return 0.0, 0.0
    # Match build_variant_metric's handling of ALT exceeding the recorded DP.
    alt = min(alt, depth)
    return alt, depth - alt


def parse_s_qc(value: str) -> set[str]:
    if value is None or str(value).strip() == "":
        return set()
    aliases = {"DBIT": "DBIT", "FFPE": "FFPE"}
    out = set()
    for token in str(value).replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        key = token.upper()
        if key not in aliases:
            raise SystemExit(f"Unknown --s_qc value: {token}")
        out.add(aliases[key])
    return out


def read_tumor_labels(path: Path) -> dict[str, float]:
    labels = {}
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "spot" not in reader.fieldnames or "tumor" not in reader.fieldnames:
            raise SystemExit(f"tumor_spot_meta must contain spot and tumor columns: {path}")
        for row in reader:
            value = as_float(row.get("tumor"))
            if not math.isnan(value):
                labels[norm_spot(row["spot"])] = value
    return labels


def read_population_af(path: Path) -> dict[str, float]:
    af = {}
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                continue
            info = dict(token.split("=", 1) for token in fields[7].split(";") if "=" in token)
            values = info.get("AF", "").split(",")
            for alt, value in zip(fields[4].split(","), values):
                frequency = as_float(value)
                if not math.isnan(frequency):
                    af[norm_variant(f"{fields[0]}:{fields[1]}:{fields[3]}:{alt}")] = frequency
    return af


def snp_af_filter_reason(value: Any, max_population_af: float = MAX_POPULATION_AF) -> str:
    """Unknown AF is eligible, not zero; a supplied invalid AF is not eligible."""
    frequency = as_float(value)
    if math.isnan(frequency):
        return ""
    if not math.isfinite(frequency) or frequency < 0:
        return "SNP_AF_INVALID"
    return "SNP_AF_ABOVE_MAX" if frequency > max_population_af else ""


def read_metric_scope(path: Path) -> dict[str, dict[str, Any]]:
    """Use uniquely mapped RNA10/10 support, never a calling or QC ranking gate."""
    rows = {}
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"variant", "type", "energy_z_score", "n_alt_position", "m_wt_position"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"variant metric missing required columns: {sorted(missing)}")
        for row in reader:
            support = [as_float(row[column]) for column in ("n_alt_position", "m_wt_position")]
            if not all(math.isfinite(value) and value >= 10 for value in support):
                continue
            variant = norm_variant(row["variant"])
            if (str(row.get("type", "")).strip().lower() in {"multimapping", "multi_mapping"}
                    or variant.lower().startswith("mm_")):
                continue
            if not variant or variant in rows:
                raise SystemExit(f"Empty or duplicate depth-eligible variant: {variant!r}")
            rows[variant] = dict(row, variant_id=variant, call_gate_pass=0,
                                 type_gate_pass="", qc_requested=0, is_somatic_call=0,
                                 call_status="NOT_EVALUATED", call_filter_reasons="")
    return rows


def filter_candidate_types(
    calls: Iterable[str], rows: dict[str, dict[str, Any]], af: Mapping[str, float],
    max_population_af: float = MAX_POPULATION_AF,
) -> list[str]:
    """Apply annotation gates only after the numerical calling gates."""
    # Annotation metadata is retained even when type was not used for a decision.
    for variant, row in rows.items():
        frequency = af.get(variant, math.nan)
        row["population_AF"] = frequency if not math.isnan(frequency) else ""
    kept = []
    for variant in calls:
        row = rows[variant]
        kind = str(row.get("type", "")).strip().lower()
        frequency = af.get(variant, math.nan)
        reason = ""
        if kind == "snp":
            reason = snp_af_filter_reason(frequency, max_population_af)
        elif kind != "somatic":
            reason = "EXCLUDED_VARIANT_TYPE"
        row["type_gate_pass"] = int(not reason)
        if reason:
            row.update(call_status="FILTERED_TYPE", call_filter_reasons=reason)
        else:
            row.update(call_status="PENDING_QC", qc_requested=1)
            kept.append(variant)
    return kept


def read_build_admitted_variants(path: Path) -> set[str]:
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"variant", "tree_admitted"}.issubset(reader.fieldnames or []):
            raise SystemExit(f"build variant weights must contain variant and tree_admitted columns: {path}")
        return {
            norm_variant(row["variant"]) for row in reader
            if as_float(row["tree_admitted"]) == 1
        }


def tokenize_newick(text: str) -> list[str]:
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "(),:;":
            tokens.append(ch)
            i += 1
            continue
        if ch == "'":
            j = i + 1
            buf = []
            while j < len(text):
                if text[j] == "'":
                    break
                buf.append(text[j])
                j += 1
            tokens.append("".join(buf))
            i = j + 1
            continue
        j = i
        while j < len(text) and (not text[j].isspace()) and text[j] not in "(),:;":
            j += 1
        tokens.append(text[i:j])
        i = j
    return tokens


def read_nwk_clades(path: Path) -> list[set[str]]:
    tokens = tokenize_newick(path.read_text())
    clades = []

    def parse_subtree(i: int) -> tuple[set[str], int]:
        if tokens[i] == "(":
            i += 1
            children = []
            while i < len(tokens):
                leaves, i = parse_subtree(i)
                children.append(leaves)
                if i < len(tokens) and tokens[i] == ",":
                    i += 1
                    continue
                if i < len(tokens) and tokens[i] == ")":
                    i += 1
                    break
            if i < len(tokens) and tokens[i] not in {",", ")", ":"}:
                i += 1
            if i < len(tokens) and tokens[i] == ":":
                i += 2
            leaves = set().union(*children) if children else set()
            clades.append(leaves)
            return leaves, i

        label = norm_spot(tokens[i])
        i += 1
        if i < len(tokens) and tokens[i] == ":":
            i += 2
        return {label}, i

    if tokens:
        parse_subtree(0)
    return clades


def refine_labels_from_nwk(
    path: Path, labels: Mapping[str, float], *,
    min_clone_size: int = MIN_CLONE_SIZE, tumor_clone_frac: float = TUMOR_CLONE_FRAC,
) -> dict[str, float]:
    """One-pass union of tumor-majority clades; preserve original tumor spots."""
    refined = dict(labels)
    for clade in read_nwk_clades(path):
        spots = [spot for spot in clade if spot in labels]
        if len(spots) < min_clone_size:
            continue
        frac = sum(1 for spot in spots if labels[spot] > 0) / len(spots)
        if frac >= tumor_clone_frac:
            refined.update({spot: 1.0 for spot in spots})
    return refined


def call_variants(
    matrix_path: Path,
    candidates: Mapping[str, Mapping[str, str]],
    labels: Mapping[str, float],
    *,
    max_normal_rna_vaf: float | None = MAX_NORMAL_RNA_VAF,
    spot_depth_cap: float = SPOT_DEPTH_CAP,
    min_tumor_alt_spots: int = MIN_TUMOR_ALT_SPOTS,
    min_delta_vaf: float = defaults.CALL_MIN_DELTA_VAF,
    min_build_delta_vaf: float = MIN_BUILD_DELTA_VAF,
    build_admitted: set[str] | frozenset[str] = frozenset(),
    normal_vaf_delta_penalty: float = NORMAL_VAF_DELTA_PENALTY,
    min_log2or: float | None = MIN_LOG2OR,
    decisions: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    calls = []
    with gzip.open(matrix_path, "rt") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        spots = [norm_spot(x) for x in header[3:]]
        cols = []
        for i, spot in enumerate(spots):
            if spot not in labels:
                continue
            cols.append((i + 3, "tumor" if labels[spot] > 0 else "normal"))

        for line in handle:
            head = line.rstrip("\n").split("\t", 3)
            if len(head) < 3:
                continue
            variant = norm_variant(head[1])
            if variant not in candidates:
                continue
            row = head if len(head) == 3 else head[:3] + head[3].split("\t")

            tumor_alt = tumor_wt = normal_alt = normal_wt = 0.0
            tumor_alt_spots = 0
            for i, group in cols:
                if i >= len(row) or not row[i]:
                    continue
                alt, wt = parse_alt_wt(row[i])
                has_alt = alt > 0
                depth = alt + wt
                if spot_depth_cap > 0 and depth > spot_depth_cap:
                    scale = spot_depth_cap / depth
                    alt *= scale
                    wt *= scale
                if group == "tumor":
                    tumor_alt += alt
                    tumor_wt += wt
                    tumor_alt_spots += int(has_alt)
                else:
                    normal_alt += alt
                    normal_wt += wt

            tumor_depth = tumor_alt + tumor_wt
            normal_depth = normal_alt + normal_wt
            if decisions is not None:
                decisions[variant].update(
                    tumor_alt_count=tumor_alt, tumor_wt_count=tumor_wt, tumor_depth=tumor_depth,
                    normal_alt_count=normal_alt, normal_wt_count=normal_wt, normal_depth=normal_depth,
                    tumor_alt_spots=tumor_alt_spots,
                )
            if tumor_depth <= 0 or normal_depth <= 0:
                if decisions is not None:
                    decisions[variant].update(call_status="FILTERED_CALL_GATES",
                                              call_filter_reasons="NO_TUMOR_OR_NORMAL_RNA_COVERAGE")
                continue
            tumor_vaf = tumor_alt / tumor_depth
            normal_vaf = normal_alt / normal_depth
            delta_vaf = tumor_vaf - normal_vaf
            required_delta_vaf = (
                min_build_delta_vaf if variant in build_admitted else min_delta_vaf
            ) + normal_vaf_delta_penalty * normal_vaf
            log2or = math.log2(
                ((tumor_alt + 0.5) * (normal_wt + 0.5))
                / ((tumor_wt + 0.5) * (normal_alt + 0.5))
            )

            reasons = []
            for reason, passed in (
                ("LOW_TUMOR_ALT_SPOTS", tumor_alt_spots >= min_tumor_alt_spots),
                ("LOW_DELTA_VAF", delta_vaf >= required_delta_vaf
                 or math.isclose(delta_vaf, required_delta_vaf, rel_tol=0.0, abs_tol=1e-12)),
                ("LOW_LOG2OR", min_log2or is None or log2or >= min_log2or),
                ("TUMOR_VAF_BELOW_NORMAL", tumor_vaf >= normal_vaf),
                ("HIGH_NORMAL_RNA_VAF", max_normal_rna_vaf is None or normal_vaf <= max_normal_rna_vaf),
            ):
                if not passed:
                    reasons.append(reason)
            if decisions is not None:
                decisions[variant].update(
                    tumor_vaf=tumor_vaf, normal_vaf=normal_vaf, delta_vaf=delta_vaf,
                    required_delta_vaf=required_delta_vaf, log2or=log2or,
                    call_gate_pass=int(not reasons), call_filter_reasons=";".join(reasons),
                    call_status="FILTERED_CALL_GATES" if reasons else "PENDING_TYPE",
                )
            if not reasons:
                calls.append(variant)
    return calls


def variants_for_qc(calls: Iterable[str]) -> list[dict[str, Any]]:
    variants = []
    for variant in sorted(set(norm_variant(x) for x in calls)):
        parts = variant.split(":")
        if len(parts) != 4:
            raise SystemExit(f"Cannot parse variant for QC: {variant}")
        chrom, pos, ref, alt = parts
        variants.append({"chrom": chrom, "pos": int(pos), "ref": ref, "alt": alt, "variant_id": variant})
    return variants


def qc_failure_reasons(row: Mapping[str, Any]) -> list[str]:
    status = str(row.get("status", "")).strip()
    if status.upper() == "PASS":
        return []
    reason_text = str(row.get("filter_reasons", "")).strip() if status.upper() == "FAIL" else status
    reasons = [
        reason
        for reason in reason_text.split(";")
        if reason and reason.upper() not in {"PASS", "FAIL"}
    ]
    return reasons or [status or "FAIL"]


def read_prior_qc(
    path: Path | None, *, context: dict[str, Any] | None = None,
    unverified: set[str] | None = None,
) -> dict[str, Mapping[str, str]]:
    if path is None or not path.is_file():
        return {}
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or [])
        if fields == {"variant_id", "type"}:
            details = path.with_name(path.stem + ".details.tsv")
            if not details.is_file():
                raise SystemExit(f"Two-column merged table is not a QC cache; missing QC details: {details}")
            return read_prior_qc(details, context=context, unverified=unverified)
        variant_column = "variant_id" if "variant_id" in fields else "variant" if "variant" in fields else None
        if variant_column is None or "status" not in fields:
            raise SystemExit(f"variant quality TSV must contain variant_id/variant and status columns: {path}")
        if not fields.intersection(QC_EVIDENCE_COLUMNS):
            raise SystemExit(f"variant quality TSV has no RNA QC metric columns: {path}")
        rows = {
            norm_variant(row[variant_column]): row
            for row in reader
            if str(row.get(variant_column, "")).strip()
            and any(str(row.get(column, "")).strip() for column in QC_EVIDENCE_COLUMNS)
        }
    if context is not None:
        try:
            unknown = read_qc_context(path, context, rows)
        except ValueError as exc:
            print(f"[INFO] Regenerate requested call QC for changed context: {exc}", file=sys.stderr)
            if unverified is not None:
                unverified.update(rows)
            return {}
        if unverified is not None:
            unverified.update(unknown)
        # Legacy evidence cannot establish the corrected fragment/mapping semantics.
        for variant in unknown:
            rows.pop(variant, None)
    return rows


def apply_bam_qc(
    calls: list[str],
    bam_path: Path,
    dbit_spot_meta_tsv: Path | None,
    s_qc: set[str],
    threads: int,
    samtools: str,
    *,
    prior_qc_path: Path | None = None,
    max_depth: int = defaults.RNA_VARIANT_QC_MAX_DEPTH,
    chunk_size: int = defaults.RNA_VARIANT_QC_CHUNK_SIZE,
    subsample_frac: float = defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC,
    subsample_seed: int = defaults.QC_STANDALONE_SUBSAMPLE_SEED,
    ffpe_filter_mode: str = "none",
    read_name_rewrite: str = "none",
    original_bam_path: str | None = None,
    reference_fasta: str | None = None,
    merged_qc_path: Path | None = None,
    candidate_rows: dict[str, dict[str, Any]] | None = None,
    max_population_af: float = MAX_POPULATION_AF,
) -> tuple[list[str], Counter[str]]:
    if "FFPE" in s_qc and ffpe_filter_mode == "none":
        ffpe_filter_mode = "stranded"
    qc_options = dict(
        samtools=samtools, threads=max(int(threads), 1), chunk_size=max(int(chunk_size), 1),
        subsample_frac=float(subsample_frac), subsample_seed=int(subsample_seed),
        max_depth=max(int(max_depth), 1), ffpe_filter_mode=ffpe_filter_mode,
        strip_exclude="DBIT" in s_qc,
        include_secondary=True,  # call receives the mapping-filtered curated BAM.
        read_name_rewrite=read_name_rewrite,
        original_bam_path=original_bam_path,
        reference_fasta=reference_fasta,
        spot_meta_tsv=str(dbit_spot_meta_tsv) if "DBIT" in s_qc and dbit_spot_meta_tsv else None,
    )
    context = make_qc_context(str(bam_path), **qc_options)
    unverified: set[str] = set()
    rows_by_variant = read_prior_qc(prior_qc_path, context=context, unverified=unverified)
    qc_sources = {variant: "prior" for variant in rows_by_variant}
    # Legacy manifests flag rare SNPs as "snp"/"near_variants"; redo their BAM QC instead of trusting that status.
    refresh = {
        norm_variant(variant) for variant in calls
        if {reason.lower() for reason in qc_failure_reasons(rows_by_variant.get(norm_variant(variant), {}))}
        & {"snp", "near_variants"}
    }
    for variant in refresh:
        rows_by_variant.pop(variant, None)
    missing_calls = [variant for variant in calls if norm_variant(variant) not in rows_by_variant]
    if missing_calls:
        qc_rows = filter_rna_variant_quality(
            variants=variants_for_qc(missing_calls),
            bam_path=str(bam_path),
            **qc_options,
        )
        unverified.difference_update(norm_variant(row["variant_id"]) for row in qc_rows)
        rows_by_variant.update({norm_variant(row["variant_id"]): row for row in qc_rows})
        qc_sources.update({norm_variant(row["variant_id"]):
                           "call_refreshed" if norm_variant(row["variant_id"]) in refresh else "call_new"
                           for row in qc_rows})
    unique_calls = set(map(norm_variant, calls))
    unique_missing = set(map(norm_variant, missing_calls))
    print(f"qc_reused={len(unique_calls - unique_missing)} qc_evaluated={len(unique_missing)} "
          f"qc_refreshed_annotation_status={len(refresh)}", file=sys.stderr)
    kept = []
    reasons = Counter()
    for variant in calls:
        variant = norm_variant(variant)
        row = rows_by_variant.get(variant)
        if row is None:
            raise SystemExit(f"Missing QC metrics for variant: {variant}")
        failure_reasons = qc_failure_reasons(row)
        if failure_reasons:
            reasons.update(set(failure_reasons))
        else:
            kept.append(variant)
        if candidate_rows is not None:
            candidate_rows[variant].update(
                call_status="FILTERED_QC" if failure_reasons else "CALLED",
                call_filter_reasons="QC_FAILED" if failure_reasons else "",
                is_somatic_call=int(not failure_reasons),
            )
    if merged_qc_path is not None:
        write_merged_qc(merged_qc_path, rows_by_variant, candidate_rows=candidate_rows,
                        qc_sources=qc_sources, max_population_af=max_population_af)
        evidence = (merged_qc_path.with_name(merged_qc_path.stem + ".details.tsv")
                    if candidate_rows is not None else merged_qc_path)
        write_qc_context(evidence, context, unverified)
    return sorted(set(kept)), reasons


def write_call_list(path: Path, calls: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for variant in sorted(set(calls)):
            handle.write(variant + "\n")


def merged_variant_type(
    variant: str, row: Mapping[str, Any], qc: Mapping[str, Any],
    max_population_af: float = MAX_POPULATION_AF,
) -> str | None:
    """Summarize annotation/QC, not calling gates; None means outside scope."""
    kind = str(row.get("type", "")).strip().lower()
    support = [as_float(row.get(column)) for column in ("n_alt_position", "m_wt_position")]
    if (kind in {"multimapping", "multi_mapping"} or variant.lower().startswith("mm_")
            or not all(math.isfinite(value) and value >= 10 for value in support)):
        return None
    # Editing wins over overlapping SNP annotations; no combined type is needed.
    if "rnaedit" in kind or "rna_edit" in kind:
        return "RNAedit"
    if kind == "snp":
        reason = snp_af_filter_reason(row.get("population_AF"), max_population_af)
        if reason == "SNP_AF_INVALID":
            return None
        if reason == "SNP_AF_ABOVE_MAX":
            return "high_freq_snp"
        # Rare SNPs and SNPs with unknown AF remain candidates for the same QC.
    elif kind not in {"somatic", "novel"}:
        raise SystemExit(f"Unsupported metric variant type for {variant}: {kind!r}")
    # Legacy encode status mixes annotation with BAM QC; only real QC failures count as low quality.
    non_qc = {"snp", "near_variants", "rnaedit", "rna_edit", "snp_rnaedit", "rnaedit_snp",
              "not_evaluated", "na", ""}
    if qc and str(qc.get("status", "")).strip():
        failures = {reason.strip().lower() for reason in qc_failure_reasons(qc)} - non_qc
        if failures:
            return "low_quality"
    return "somatic"


def write_merged_qc(
    path: Path, rows_by_variant: Mapping[str, Mapping[str, Any]], *,
    candidate_rows: Mapping[str, Mapping[str, Any]] | None = None,
    qc_sources: Mapping[str, str] | None = None,
    max_population_af: float = MAX_POPULATION_AF,
) -> None:
    """Write a two-column scope; save actual QC evidence separately for reuse."""
    if candidate_rows is None:
        # Existing QC-only helper users do not supply a complete candidate scope.
        write_qc_details(path, rows_by_variant)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    details = {}
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["variant_id", "type"])
        for variant in sorted(candidate_rows):
            qc = rows_by_variant.get(variant, {})
            kind = merged_variant_type(variant, candidate_rows[variant], qc, max_population_af)
            if kind is None:
                continue
            writer.writerow([variant, kind])
            if qc:
                details[variant] = dict(qc, qc_source=(qc_sources or {}).get(variant, "prior"))
    write_qc_details(path.with_name(path.stem + ".details.tsv"), details)


def write_qc_details(
    path: Path, rows_by_variant: Mapping[str, Mapping[str, Any]],
) -> None:
    """Persist only available QC evidence, never invent a PASS for missing QC."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = set(QC_EVIDENCE_COLUMNS)
    for row in rows_by_variant.values():
        fields.update(row.keys())
    fields.discard("variant")
    ordered = ["variant_id", "status", "filter_reasons"] + sorted(fields - {"variant_id", "status", "filter_reasons"})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for variant in sorted(rows_by_variant):
            row = dict(rows_by_variant[variant])
            row["variant_id"] = variant
            writer.writerow({key: row.get(key, "") for key in ordered})


def main() -> int:
    args = parse_args()
    tumor_spot_meta = Path(args.tumor_spot_meta)
    metric_tsv = Path(args.metric_tsv)
    rna_matrix = Path(args.rna_matrix)
    nwk = Path(args.nwk)
    bam = Path(args.bam)
    output_list = Path(args.output_list)
    dbit_spot_meta_tsv = Path(args.dbit_spot_meta_tsv) if args.dbit_spot_meta_tsv else tumor_spot_meta
    prior_qc_path = Path(args.variant_quality_tsv) if args.variant_quality_tsv else None
    build_weights_path = Path(args.build_variant_weights) if args.build_variant_weights else None
    if build_weights_path is None and nwk.name.endswith("_predict_tree.nwk"):
        build_weights_path = nwk.with_name(nwk.name.removesuffix("_predict_tree.nwk") + "_predict_variant_weights.tsv")
    build_admitted = read_build_admitted_variants(build_weights_path) if build_weights_path is not None else set()
    s_qc = parse_s_qc(args.s_qc)

    original_labels = read_tumor_labels(tumor_spot_meta)
    labels = original_labels
    if not args.no_tree_tumor_expansion and args.nwk.upper() != "NA":
        labels = refine_labels_from_nwk(nwk, labels, min_clone_size=args.min_clone_size,
                                        tumor_clone_frac=args.tumor_clone_frac)
    region_path = Path(args.region_labels_tsv) if args.region_labels_tsv else output_list.with_name("somatic_call.regions.tsv")
    region_path.parent.mkdir(parents=True, exist_ok=True)
    with region_path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["spot", "original_tumor", "tumor"])
        writer.writerows((s, int(original_labels[s] > 0), int(labels[s] > 0)) for s in sorted(labels))
    inferred_vcf = metric_tsv.with_name(metric_tsv.name.replace("_variant_metric.tsv", ".asvcf.withAF.withREDI.vcf.gz"))
    annotated_vcf = Path(args.annotated_vcf) if args.annotated_vcf else inferred_vcf if inferred_vcf != metric_tsv and inferred_vcf.is_file() else None
    scope = read_metric_scope(metric_tsv)
    candidates = {}
    for variant, row in scope.items():
        row["build_admitted"] = int(variant in build_admitted)
        energy_z = as_float(row.get("energy_z_score"))
        if variant not in build_admitted and (not math.isfinite(energy_z) or energy_z < args.min_energy_z):
            row.update(call_status="FILTERED_CALL_GATES", call_filter_reasons="LOW_OR_INVALID_ENERGY_Z")
        else:
            candidates[variant] = row
            row.update(call_status="MISSING_RNA_COUNTS", call_filter_reasons="MISSING_RNA_MATRIX_ROW")
    gate_calls = call_variants(
        rna_matrix,
        candidates,
        labels,
        max_normal_rna_vaf=args.max_normal_rna_vaf,
        spot_depth_cap=args.spot_depth_cap,
        min_tumor_alt_spots=args.min_tumor_alt_spots,
        min_delta_vaf=args.min_delta_vaf,
        min_build_delta_vaf=args.min_build_delta_vaf,
        build_admitted=build_admitted,
        normal_vaf_delta_penalty=args.normal_vaf_delta_penalty,
        min_log2or=args.min_log2or,
        decisions=scope,
    )
    af = read_population_af(annotated_vcf) if annotated_vcf is not None else {}
    raw_calls = filter_candidate_types(gate_calls, scope, af, args.max_population_af)
    print(f"rna_depth_scope={len(scope)} energy_or_build_pass={len(candidates)} "
          f"call_gates_pass={len(gate_calls)} type_pass={len(raw_calls)}", file=sys.stderr)
    merged_qc_path = Path(args.merged_variant_quality_tsv) if args.merged_variant_quality_tsv else output_list.with_name("somatic_call.merged_QC.tsv")
    final_calls, reason_counts = apply_bam_qc(
        raw_calls,
        bam,
        dbit_spot_meta_tsv,
        s_qc,
        args.threads,
        args.samtools,
        prior_qc_path=prior_qc_path,
        max_depth=args.qc_max_depth,
        chunk_size=args.qc_chunk_size,
        subsample_frac=args.qc_subsample_frac,
        subsample_seed=args.qc_subsample_seed,
        ffpe_filter_mode=args.ffpe_filter,
        read_name_rewrite=args.qc_read_name_rewrite,
        original_bam_path=args.original_bam,
        reference_fasta=args.reference_fasta,
        merged_qc_path=merged_qc_path,
        candidate_rows=scope,
        max_population_af=args.max_population_af,
    )
    write_call_list(output_list, final_calls)

    print(
        f"raw={len(raw_calls)} kept={len(final_calls)} "
        f"removed={len(set(raw_calls)) - len(final_calls)} s_qc={','.join(sorted(s_qc)) or 'none'}",
        file=sys.stderr,
    )
    for reason in sorted(reason_counts):
        print(f"{reason}={reason_counts[reason]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
