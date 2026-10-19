#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Mapping, Sequence, TextIO

import numpy as np
from scipy.special import ndtri

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from spVarpy import defaults
from utils import detect_pixel_start, norm_pixel_name
from libexec.mm_scope import is_mm_variant, validate_rank_scope
from spVarpy.variant_quality import load_variant_annotation_failures, load_variant_quality_failures, load_variant_quality_evidence, variant_failure_reason


@dataclass
class Candidate:
    metric_rank: int
    variant_id: str
    variant: str
    variant_type: str
    source: str
    energy_z_score: float
    energy_distance: float
    n_alt_position: str
    m_wt_position: str
    null_distribution_mean: float = float("nan")
    null_distribution_sd: float = float("nan")
    spot_idx: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int32))
    alt: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    depth: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    seed_weight: float = 0.0
    weight: float = 0.0
    power: float = float("-inf")
    used_for_embedding: bool = False
    spatial_rank: int | None = None
    vafrank_rank: int | None = None
    best_source_rank: int | None = None
    combined_rank: int | None = None
    rank_prior_score: float = 0.0
    solid_somatic: bool = False
    qc_status: str = "NOT_EVALUATED"
    training_eligible: bool = False
    null_calibration_mode: str = "not_used_for_training"


def open_text(path: str | Path) -> TextIO:
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def open_write_text(path: str | Path) -> TextIO:
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "wt")
    return open(text, "w")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the selected encoder from available feature views "
            "and prepare mutation candidates for the tree stage."
        )
    )
    parser.add_argument("--variant-metric", default=None)
    parser.add_argument("--require-qc", action="store_true",
                        help="Require actual RNA QC evidence for uniquely mapped training candidates.")
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--mm-matrix", default=None)
    parser.add_argument("--iteration-dir", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--exp-mat", default=None)
    parser.add_argument("--spot-meta-tsv", default=None)
    parser.add_argument("--patho-img", default=None)
    parser.add_argument("--embedding-script", default=str(SCRIPT_DIR / "starTrak_embedding.py"))
    parser.add_argument("--final-embedding", required=True)
    parser.add_argument("--final-matrix", required=True)
    parser.add_argument("--final-list", required=True)
    parser.add_argument("--candidate-somatic-matrix", required=True)
    parser.add_argument("--candidate-list", required=True)
    parser.add_argument("--weight-tsv", required=True)
    parser.add_argument(
        "--solid-germline-list",
        "--solid_germline_list",
        dest="solid_germline_list",
        default=None,
        help="Variant list unconditionally excluded from encode tree candidates.",
    )
    parser.add_argument(
        "--solid-somatic-list",
        "--solid_somatic_list",
        dest="solid_somatic_list",
        default=None,
        help="Variant list appended to encode tree candidates outside normal selection.",
    )
    parser.add_argument("--vafrank-top-variants", default=None)
    parser.add_argument("--candidate-top-n", type=int, default=defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
                        help="Raw rank scan for training and initialization, including QC top-up. Default: %(default)s.")
    parser.add_argument("--admission-top-n", type=int, default=defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
                        help="Fixed raw rank limit per source for build admission, independent of initialization top-up. Default: %(default)s.")
    parser.add_argument(
        "--variant-quality-tsv",
        default=None,
        help="Optional RNA variant quality TSV; status != PASS variants are removed from train inputs.",
    )
    parser.add_argument(
        "--multi_mapping4lineage",
        action="store_true",
        help="Keep type=multimapping candidates for encode/predict tracing without applying RNA variant QC failures.",
    )
    parser.add_argument(
        "--annotated-vcf",
        default=None,
        help="Optional varanno annotated VCF(.gz); SNP/RNA-edit variants are removed from train inputs.",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=defaults.TRAIN_MAX_ITER,
        help="Neural-network epochs when --embedding-max-epochs is not supplied. Default: %(default)s.",
    )
    parser.add_argument("--knn-k", type=int, default=defaults.GRAPH_KNN_K,
                        help="Neighbors for the embedding cluster preview graph. Default: %(default)s.")
    parser.add_argument("--device", default=defaults.TRAIN_DEVICE, help="Training device: auto, cuda, mps, or cpu. auto checks cuda, then mps, then cpu.")
    parser.add_argument(
        "--threads",
        "--embedding-threads",
        dest="threads",
        type=int,
        default=defaults.STANDALONE_THREADS,
        help="CPU workers to pass through to starTrak_embedding vafrank sidecar scoring.",
    )
    parser.add_argument("--seed", type=int, default=defaults.env_seed())
    parser.add_argument("--encoder4encode", choices=("fusion", "multiview", "multiview_mut"), default=defaults.ENCODER4ENCODE,
                        help="ED fusion, a continuous-view autoencoder, or an autoencoder with selected ALT/depth counts. Default: %(default)s.")
    parser.add_argument("--ed-normalization4encode", dest="ed_normalization", choices=("euclidean_diameter", "max_axis_span"), default=defaults.ED_NORMALIZATION)
    parser.add_argument(
        "--embedding-max-epochs",
        type=int,
        default=None,
        help="Neural-network epochs for multimodal fusion; overrides --max-iterations.",
    )
    parser.add_argument(
        "--embedding-lr",
        type=float,
        default=defaults.TRAIN_EMBEDDING_LR,
        help="Learning rate for multimodal neural-network training. Default: %(default)s.",
    )
    parser.add_argument(
        "--embedding-max-grad-norm",
        type=float,
        default=defaults.TRAIN_EMBEDDING_MAX_GRAD_NORM,
        help="Gradient clipping for multimodal neural-network training; <=0 disables clipping.",
    )
    return parser.parse_args()


def parse_float(value: object) -> float:
    try:
        out = float(str(value))
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def canonical_variant_key(value: object) -> str:
    text = str(value).strip()
    if "|" in text:
        text = text.rsplit("|", 1)[-1].strip()
    if text.startswith("mm_"):
        text = text[3:]
    parts = text.split(":")
    if len(parts) < 4:
        return ""
    chrom = parts[0].strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    chrom = chrom.upper()
    if chrom in {"M", "MT"}:
        chrom = "MT"
    try:
        pos = str(int(float(parts[1].strip())))
    except ValueError:
        return ""
    ref = parts[2].strip().upper()
    alt = parts[3].strip().upper()
    if not chrom or not pos or not ref or not alt:
        return ""
    return f"{chrom}:{pos}:{ref}:{alt}"


def load_solid_variant_list(
    path: str | Path | None, *, option_name: str
) -> dict[str, str]:
    if path is None or str(path).strip() == "":
        return {}
    list_path = Path(path).expanduser()
    if not list_path.is_file():
        raise SystemExit(f"{option_name} does not exist: {list_path}")
    requested: dict[str, str] = {}
    with open_text(list_path) as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = str(raw_line).strip()
            if not line or line.startswith("#"):
                continue
            cells = [cell.strip() for cell in line.split("\t") if cell.strip()]
            key = ""
            original = ""
            for cell in cells:
                candidate = canonical_variant_key(cell)
                if candidate:
                    key = candidate
                    original = cell
                    break
            if not key:
                lowered_cells = {cell.lower() for cell in cells}
                if line_number == 1 and lowered_cells.intersection(
                    {"variant", "variation", "variant_id"}
                ):
                    continue
                raise SystemExit(
                    f"{option_name} line {line_number} is not CHROM:POS:REF:ALT: {line}"
                )
            requested.setdefault(key, original)
    return requested


def add_combined_energy_distance_score(rows: list[dict[str, str]], alpha: float = 0.5) -> None:
    valid: list[tuple[int, float]] = []
    for idx, row in enumerate(rows):
        energy_distance = parse_float(row.get("_ed", row.get("energy_distance")))
        z_score = parse_float(row.get("_z", row.get("energy_z_score")))
        if math.isfinite(energy_distance) and math.isfinite(z_score):
            valid.append((idx, energy_distance))
    total = len(valid)
    for rank, (idx, _) in enumerate(sorted(valid, key=lambda item: item[1], reverse=True), start=1):
        p = (total - rank + 0.5) / total
        p = min(max(p, 1e-15), 1.0 - 1e-15)
        combined = parse_float(rows[idx].get("_z", rows[idx].get("energy_z_score"))) + alpha * float(ndtri(p))
        rows[idx]["_combined_energy_distance_score"] = f"{combined:.12g}"


def parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def strip_mm_variant_prefix(value: object) -> str:
    text = str(value).strip()
    return text[3:] if text.startswith("mm_") else text


def is_known_annotation_type(value: str) -> bool:
    text = str(value).strip().lower().replace("-", "_")
    return (
        "vcf" in text
        or "snp" in text
        or "rnaedit" in text
        or "rna_edit" in text
    )


def append_reason(reasons: list[str], reason: str) -> None:
    for item in str(reason).replace(",", ";").split(";"):
        item = item.strip()
        if item and item not in reasons:
            reasons.append(item)


def train_exclusion_reason(
    *,
    variant: str,
    variant_type: str,
    failures: Mapping[str, str],
) -> str:
    reasons: list[str] = []
    if is_known_annotation_type(variant_type):
        append_reason(reasons, str(variant_type).strip() or "ANNOTATION")
    append_reason(reasons, variant_failure_reason(variant, failures))
    return ";".join(reasons)


def load_training_annotations(metric_path: str | None, annotated_vcf: str | None) -> dict[str, str]:
    """Annotation exclusion applies to every source, including VAF-only and MM."""
    if annotated_vcf and not Path(annotated_vcf).is_file():
        raise SystemExit(f"Missing annotated VCF: {annotated_vcf}")
    annotations = {canonical_variant_key(key): reason for key, reason in
                   load_variant_annotation_failures(annotated_vcf).items()}
    if metric_path:
        with open_text(metric_path) as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                kind = str(row.get("type", ""))
                if is_known_annotation_type(kind):
                    key = canonical_variant_key(row.get("variant", ""))
                    if key:
                        annotations[key] = kind
    return annotations


def load_qc_evidence(path: str | None) -> dict[str, str]:
    return {canonical_variant_key(key): value for key, value in load_variant_quality_evidence(path).items()}


def filter_training_candidates(
    candidates: Sequence[Candidate], *, annotations: Mapping[str, str],
    qc_evidence: Mapping[str, str], quality_failures: Mapping[str, str],
    excluded_germline: set[str], require_qc: bool,
) -> tuple[list[Candidate], dict[str, int]]:
    kept: list[Candidate] = []
    counts: defaultdict[str, int] = defaultdict(int)
    missing: list[str] = []
    for candidate in candidates:
        key = canonical_variant_key(candidate.variant)
        reason = ""
        if key in excluded_germline:
            reason = "SOLID_GERMLINE"
        elif is_known_annotation_type(candidate.variant_type) or key in annotations:
            reason = "ANNOTATION"
        elif candidate.source == "mm":
            candidate.qc_status = "QC_SKIPPED_MM_LINEAGE"
        else:
            status = qc_evidence.get(key, "")
            failure = variant_failure_reason(strip_mm_variant_prefix(candidate.variant), quality_failures)
            if failure or (status and status.upper() != "PASS"):
                reason = "QC_FAILED"
                candidate.qc_status = status or failure
            elif status.upper() == "PASS":
                candidate.qc_status = "PASS"
            elif require_qc:
                missing.append(candidate.variant)
                reason = "QC_NOT_EVALUATED"
        if reason:
            counts[reason] += 1
        else:
            candidate.training_eligible = True
            kept.append(candidate)
    if missing:
        raise SystemExit(f"RNA QC was required but {len(missing)} raw-top training candidates have no "
                         f"evaluated QC evidence: {','.join(missing[:20])}. Run the candidate-only QC stage.")
    if not kept:
        raise SystemExit("No training candidates remain after annotation/QC filtering of the raw top-rank union.")
    total = sum(candidate.rank_prior_score for candidate in kept)
    if total <= 0:
        raise SystemExit("Filtered training candidates have no positive fixed RRF weights.")
    for candidate in kept:
        candidate.seed_weight = candidate.weight = candidate.rank_prior_score / total
    return kept, dict(counts)


def load_quality_ranked_initial_variants(
    path: str | Path | None,
    *,
    spatial_top_n: int = defaults.SPATIAL_INITIAL_TOP_N,
    vafrank_top_n: int = defaults.VAFRANK_INITIAL_TOP_N,
    excluded_variant_keys: set[str] | None = None,
    allowed_variant_keys: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    if not path:
        raise SystemExit("--variant-quality-tsv is required to choose predict initial variants.")
    tsv_path = Path(path)
    if not tsv_path.is_file():
        raise SystemExit(f"Missing variant quality TSV for predict initial variants: {tsv_path}")
    spatial_rows: list[tuple[int, int, str]] = []
    vafrank_rows: list[tuple[int, int, str]] = []
    with open_text(tsv_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = set(reader.fieldnames or [])
        required = {"variant_id", "rank_spatial", "rank_vafrank", "status"}
        missing = required - fieldnames
        if missing:
            raise SystemExit(f"variant quality TSV missing columns for predict initial variants: {sorted(missing)}")
        for order_idx, row in enumerate(reader):
            variant = str(row.get("variant_id", "")).strip()
            status = str(row.get("status", "")).strip().upper()
            if not variant or status != "PASS":
                continue
            if canonical_variant_key(variant) in (excluded_variant_keys or set()):
                continue
            if allowed_variant_keys is not None and (("mm|" if variant.startswith("mm_") else "") + canonical_variant_key(variant)) not in allowed_variant_keys:
                continue
            spatial_rank = parse_float(row.get("rank_spatial"))
            if math.isfinite(spatial_rank):
                spatial_rows.append((int(spatial_rank), order_idx, variant))
            vafrank_rank = parse_float(row.get("rank_vafrank"))
            if math.isfinite(vafrank_rank):
                vafrank_rows.append((int(vafrank_rank), order_idx, variant))
    def top_unique(rows: list[tuple[int, int, str]], limit: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for _, _, variant in sorted(rows):
            if variant in seen:
                continue
            out.append(variant)
            seen.add(variant)
            if len(out) >= int(limit):
                break
        return out
    spatial_top = top_unique(spatial_rows, int(spatial_top_n))
    vafrank_top = top_unique(vafrank_rows, int(vafrank_top_n))
    if len(spatial_top) < int(spatial_top_n):
        raise SystemExit(
            f"variant quality TSV has only {len(spatial_top)} PASS rank_spatial variants; "
            f"need {int(spatial_top_n)}."
        )
    if len(vafrank_top) < int(vafrank_top_n):
        raise SystemExit(
            f"variant quality TSV has only {len(vafrank_top)} PASS genome-wide rank_vafrank variants; "
            f"need {int(vafrank_top_n)}."
        )
    seen_initial: set[str] = set()
    initial: list[str] = []
    for variant in spatial_top + vafrank_top:
        if variant in seen_initial:
            continue
        initial.append(variant)
        seen_initial.add(variant)
    return initial, spatial_top, vafrank_top


def match_initial_variants_by_quality_rank(
    candidates: Sequence[Candidate],
    ranked_variants: Sequence[str],
) -> tuple[list[Candidate], list[str]]:
    if not ranked_variants:
        return [], []
    def identity(variant: str, is_mm: bool = False) -> str:
        return ("mm|" if is_mm or variant.startswith("mm_") else "") + canonical_variant_key(variant)
    candidate_by_variant: dict[str, Candidate] = {}
    for candidate in candidates:
        key = identity(candidate.variant, candidate.source == "mm")
        if key not in candidate_by_variant:
            candidate_by_variant[key] = candidate
    selected: list[Candidate] = []
    missing: list[str] = []
    seen: set[str] = set()
    for variant in ranked_variants:
        key = identity(variant)
        if key in seen:
            continue
        seen.add(key)
        candidate = candidate_by_variant.get(key)
        if candidate is None:
            missing.append(variant)
            continue
        selected.append(candidate)
    return selected, missing


def select_optional_qc_initial_variants(
    candidates: Sequence[Candidate],
    rank_missing_values: Mapping[str, int | None],
    *,
    spatial_top_n: int = defaults.SPATIAL_INITIAL_TOP_N,
    vafrank_top_n: int = defaults.VAFRANK_INITIAL_TOP_N,
) -> tuple[list[Candidate], list[Candidate], list[Candidate]]:
    """Select existing source ranks after filtering, without requiring QC PASS."""
    source_tops: list[list[Candidate]] = []
    for source, limit in (("spatial", spatial_top_n), ("vafrank", vafrank_top_n)):
        missing_rank = rank_missing_values.get(source)
        ranked = [
            candidate for candidate in candidates
            if candidate.training_eligible
            and missing_rank is not None
            and (rank := getattr(candidate, f"{source}_rank")) is not None
            and 1 <= rank < missing_rank
        ]
        ranked.sort(key=lambda candidate: (getattr(candidate, f"{source}_rank"), candidate.variant_id))
        if len(ranked) < int(limit):
            raise SystemExit(
                f"Read-QC is disabled: only {len(ranked)} eligible variants have an original "
                f"{source} rank; need {int(limit)} for predict initialization."
            )
        source_tops.append(ranked[:int(limit)])
    spatial_top, vafrank_top = source_tops
    initial = list({candidate.variant_id: candidate for candidate in spatial_top + vafrank_top}.values())
    return initial, spatial_top, vafrank_top


def select_vafrank_only_initial_variants(
    candidates: Sequence[Candidate],
    top_n: int = defaults.VAFRANK_INITIAL_TOP_N,
) -> list[Candidate]:
    ranked = sorted(candidates, key=lambda candidate: int(candidate.metric_rank))
    if len(ranked) < int(top_n):
        raise SystemExit(
            f"vafrank-only predict initial variants require {int(top_n)} PASS variants; "
            f"found {len(ranked)}."
        )
    return ranked[: int(top_n)]


def load_candidates(
    metric_path: str | Path,
    failures: Mapping[str, str] | None = None,
    *,
    include_multimapping: bool = True,
    skip_multimapping_quality: bool = False,
    apply_filters: bool = True,
    top_n: int = defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
) -> list[Candidate]:
    rows: list[dict[str, str]] = []
    with open_text(metric_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"variant", "type", "energy_z_score", "energy_distance"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"variant metric missing columns: {sorted(missing)}")
        for row in reader:
            z = parse_float(row.get("energy_z_score"))
            if not math.isfinite(z):
                continue
            ed = parse_float(row.get("energy_distance"))
            if not math.isfinite(ed):
                continue
            row["_z"] = str(z)
            row["_ed"] = str(ed)
            combined = parse_float(row.get("combined_energy_distance_score"))
            if math.isfinite(combined):
                row["_combined_energy_distance_score"] = str(combined)
            row["_null_mean"] = str(parse_float(row.get("null_distribution_mean")))
            row["_null_sd"] = str(parse_float(row.get("null_distribution_sd")))
            rows.append(row)
    has_mm = any(is_mm_variant(row) for row in rows)
    if not include_multimapping:
        rows = [row for row in rows if not is_mm_variant(row)]
    if has_mm or any(not math.isfinite(parse_float(row.get("_combined_energy_distance_score"))) for row in rows):
        add_combined_energy_distance_score(rows)
    rows.sort(
        key=lambda row: (
            parse_float(row["_combined_energy_distance_score"]),
            parse_float(row["_z"]),
            parse_float(row["_ed"]),
        ),
        reverse=True,
    )
    candidates: list[Candidate] = []
    skipped = 0
    skipped_reasons: defaultdict[str, int] = defaultdict(int)
    failure_map = failures or {}
    for raw_rank, row in enumerate(rows, start=1):
        if raw_rank > top_n:
            break
        variant = str(row.get("variant", "")).strip()
        variant_type = str(row.get("type", "")).strip()
        source = "mm" if is_mm_variant(row) else "normal"
        if source == "mm" and not bool(include_multimapping):
            continue
        reason = train_exclusion_reason(
            variant=strip_mm_variant_prefix(variant),
            variant_type=variant_type,
            failures=failure_map,
        )
        if skip_multimapping_quality and source == "mm":
            reason = ";".join(item for item in reason.split(";") if is_known_annotation_type(item))
        if apply_filters and reason:
            skipped += 1
            for item in reason.split(";"):
                if item:
                    skipped_reasons[item] += 1
            continue
        variant_id = f"{source}|{raw_rank:06d}|{variant}"
        candidates.append(
            Candidate(
                metric_rank=raw_rank,
                variant_id=variant_id,
                variant=variant,
                variant_type=variant_type,
                source=source,
                energy_z_score=parse_float(row.get("_z")),
                energy_distance=parse_float(row.get("_ed")),
                n_alt_position=str(row.get("n_alt_position", "")),
                m_wt_position=str(row.get("m_wt_position", "")),
                null_distribution_mean=parse_float(row.get("_null_mean")),
                null_distribution_sd=parse_float(row.get("_null_sd")),
            )
        )
    if skipped:
        reason_text = ",".join(f"{key}:{value}" for key, value in sorted(skipped_reasons.items()))
        print(
            f"[INFO] train removed metric candidates by QC/annotation: {skipped} ({reason_text})",
            flush=True,
        )
    if not candidates:
        raise SystemExit(f"No train candidates selected from {metric_path}")
    return candidates


def load_vafrank_candidates(
    path: str | Path,
    failures: Mapping[str, str] | None = None,
    *,
    include_multimapping: bool = True,
    apply_filters: bool = True,
    top_n: int = defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
) -> list[Candidate]:
    rows: list[dict[str, str]] = []
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"vafrank_rank", "variant", "vafrank_score"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"vafrank top variants missing columns: {sorted(missing)}")
        for row in reader:
            variant = str(row.get("variant", "")).strip()
            if not variant:
                continue
            rank = parse_float(row.get("vafrank_rank"))
            score = parse_float(row.get("vafrank_zscore"))
            if not math.isfinite(score):
                score = parse_float(row.get("vafrank_score"))
            if not (math.isfinite(rank) and math.isfinite(score)):
                continue
            row["_rank"] = str(int(rank))
            row["_score"] = str(score)
            row["_distance"] = str(parse_float(row.get("vafrank_distance")))
            row["_null_mean"] = str(parse_float(row.get("vafrank_null_mean")))
            row["_null_sd"] = str(parse_float(row.get("vafrank_null_sd")))
            rows.append(row)
    validate_rank_scope(rows, "joint" if include_multimapping else "exclude", path)
    if not include_multimapping:
        rows = [row for row in rows if not is_mm_variant(row)]
    rows.sort(key=lambda row: int(row["_rank"]))

    candidates: list[Candidate] = []
    skipped = 0
    skipped_reasons: defaultdict[str, int] = defaultdict(int)
    failure_map = failures or {}
    for row in rows:
        rank = int(row["_rank"])
        if not 1 <= rank <= top_n:
            continue
        variant = str(row.get("variant", "")).strip()
        variant_type = str(row.get("type", "") or row.get("source", "") or "vafrank").strip()
        row_source = str(row.get("source", "")).strip().lower().replace("-", "_")
        source = "mm" if variant.startswith("mm_") or row_source in {"mm", "multimapping", "multi_mapping"} else "vafrank"
        if source == "mm" and not bool(include_multimapping):
            continue
        reason = train_exclusion_reason(
            variant=variant,
            variant_type=variant_type,
            failures=failure_map,
        )
        if apply_filters and reason:
            skipped += 1
            for item in reason.split(";"):
                if item:
                    skipped_reasons[item] += 1
            continue
        variant_id = f"{source}|{rank:06d}|{variant}"
        score = max(parse_float(row.get("_score")), 0.0)
        distance = parse_float(row.get("_distance"))
        if not math.isfinite(distance):
            distance = 1.0
        candidates.append(
            Candidate(
                metric_rank=rank,
                variant_id=variant_id,
                variant=variant,
                variant_type=variant_type,
                source=source,
                energy_z_score=score,
                energy_distance=distance,
                n_alt_position=str(row.get("best_split_n_left", "")),
                m_wt_position=str(row.get("best_split_n_right", "")),
                null_distribution_mean=parse_float(row.get("_null_mean")),
                null_distribution_sd=parse_float(row.get("_null_sd")),
                used_for_embedding=parse_bool(row.get("used_for_vafrank_embedding", "")),
            )
        )
    if skipped:
        reason_text = ",".join(f"{key}:{value}" for key, value in sorted(skipped_reasons.items()))
        print(
            f"[INFO] train removed vafrank candidates by QC/annotation: {skipped} ({reason_text})",
            flush=True,
        )
    return candidates


def combine_candidate_rank_priors(
    spatial_candidates: Sequence[Candidate],
    vafrank_candidates: Sequence[Candidate],
    *,
    top_n: int = defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
    rank_prior_k: float = defaults.RRF_OFFSET,
    fill_top_n_after_hard_exclusion: bool = False,
) -> tuple[list[Candidate], dict[str, int | None]]:
    """Combine spatial and VAF ranks after explicitly filling missing ranks.

    Each available table is truncated independently at ``top_n``. A variant
    absent from an available table receives that table's maximum retained rank
    plus one. The reciprocal-rank score is therefore monotone in both ranks:
    worsening either rank can never improve the score.
    """
    def retain_source(values: Sequence[Candidate]) -> list[Candidate]:
        ranked = sorted(values, key=lambda candidate: int(candidate.metric_rank))
        # Retain the legacy keyword for callers, but never refill after exclusions.
        return [
            candidate
            for candidate in ranked
            if 1 <= int(candidate.metric_rank) <= int(top_n)
        ]
    def identity(candidate: Candidate) -> str:
        return ("mm|" if candidate.source == "mm" else "") + canonical_variant_key(candidate.variant)
    source_candidates = {
        "spatial": retain_source(spatial_candidates),
        "vafrank": retain_source(vafrank_candidates),
    }
    active_sources = [name for name, values in source_candidates.items() if values]
    if not active_sources:
        raise SystemExit("No train candidates remain after top-N filtering.")
    ranks_by_source: dict[str, dict[str, int]] = {}
    missing_rank_by_source: dict[str, int | None] = {"spatial": None, "vafrank": None}
    for source in active_sources:
        rank_map: dict[str, int] = {}
        for candidate in source_candidates[source]:
            rank = int(candidate.metric_rank)
            key = identity(candidate)
            previous = rank_map.get(key)
            if previous is None or rank < previous:
                rank_map[key] = rank
        ranks_by_source[source] = rank_map
        missing_rank_by_source[source] = max(rank_map.values()) + 1
    representatives: dict[str, Candidate] = {}
    for source in ("spatial", "vafrank"):
        for candidate in source_candidates[source]:
            representatives.setdefault(identity(candidate), candidate)
    raw_score_by_variant: dict[str, float] = {}
    filled_ranks_by_variant: dict[str, dict[str, int]] = {}
    for variant in representatives:
        filled: dict[str, int] = {}
        score = 0.0
        for source in active_sources:
            missing_rank = missing_rank_by_source[source]
            if missing_rank is None:
                raise RuntimeError(f"Missing-rank sentinel was not assigned for {source}.")
            rank = ranks_by_source[source].get(variant, int(missing_rank))
            filled[source] = int(rank)
            score += 1.0 / (float(rank_prior_k) + float(rank))
        filled_ranks_by_variant[variant] = filled
        raw_score_by_variant[variant] = float(score)
    ranked_variants = sorted(
        representatives,
        key=lambda variant: (
            -raw_score_by_variant[variant],
            sum(filled_ranks_by_variant[variant].values()),
            variant,
        ),
    )
    combined_rank_by_variant = {
        variant: rank for rank, variant in enumerate(ranked_variants, start=1)
    }
    weight_total = float(sum(raw_score_by_variant.values()))
    if weight_total <= 1e-12:
        raise SystemExit("No multimodal train candidate rank-prior weight could be assigned.")
    kept_candidates: list[Candidate] = []
    for variant in ranked_variants:
        candidate = representatives[variant]
        filled = filled_ranks_by_variant[variant]
        candidate.spatial_rank = filled.get("spatial")
        candidate.vafrank_rank = filled.get("vafrank")
        candidate.best_source_rank = min(
            ranks[variant] for ranks in ranks_by_source.values() if variant in ranks
        )
        candidate.combined_rank = combined_rank_by_variant[variant]
        candidate.rank_prior_score = raw_score_by_variant[variant]
        weight = raw_score_by_variant[variant] / weight_total
        candidate.seed_weight = weight
        candidate.weight = weight
        kept_candidates.append(candidate)
    return kept_candidates, missing_rank_by_source


def matrix_header(path: str | Path) -> tuple[list[str], int, int]:
    with open_text(path) as handle:
        header = handle.readline().rstrip("\n").split("\t")
    lower = [item.strip().lower() for item in header]
    if "vcfvar" in lower:
        variant_idx = lower.index("vcfvar")
    elif "variation" in lower:
        variant_idx = lower.index("variation")
    elif len(header) > 1:
        variant_idx = 1
    else:
        variant_idx = 0
    return header, variant_idx, detect_pixel_start(header)


def parse_cell(value: str) -> tuple[int, int]:
    left, sep, right = str(value).partition("/")
    if sep == "" or left == "" or right == "":
        return 0, 0
    try:
        alt = int(float(left))
        depth = int(float(right))
    except ValueError:
        return 0, 0
    if depth <= 0:
        return 0, 0
    if alt < 0:
        alt = 0
    if alt > depth:
        alt = depth
    return alt, depth


def assign_counts(
    candidate: Candidate,
    fields: list[str],
    output_to_source_col: list[int],
) -> None:
    spot_idx: list[int] = []
    alt_values: list[float] = []
    depth_values: list[float] = []
    for out_idx, col_idx in enumerate(output_to_source_col):
        if col_idx < 0 or col_idx >= len(fields):
            continue
        alt, depth = parse_cell(fields[col_idx])
        if depth <= 0:
            continue
        spot_idx.append(out_idx)
        alt_values.append(float(alt))
        depth_values.append(float(depth))
    candidate.spot_idx = np.asarray(spot_idx, dtype=np.int32)
    candidate.alt = np.asarray(alt_values, dtype=np.float64)
    candidate.depth = np.asarray(depth_values, dtype=np.float64)


def apply_solid_somatic_candidates(
    candidates: list[Candidate],
    *,
    matrix_path: str | Path,
    requested: dict[str, str],
) -> dict[str, int]:
    """Mark existing hard somatics and recover missing ones directly from the raw matrix."""
    if not requested:
        return {
            "solid_somatic_effective_count": 0,
            "solid_somatic_matched_encode_candidates_count": 0,
            "solid_somatic_recovered_raw_count": 0,
        }
    existing_by_key: dict[str, Candidate] = {}
    for candidate in candidates:
        key = canonical_variant_key(candidate.variant)
        if key in requested and key not in existing_by_key:
            existing_by_key[key] = candidate
            candidate.solid_somatic = True
    pending = set(requested).difference(existing_by_key)
    recovered: list[Candidate] = []
    if pending:
        header, variant_idx, spot_start = matrix_header(matrix_path)
        output_spots = header[spot_start:]
        output_to_source_col = list(range(spot_start, len(header)))
        next_metric_rank = max(
            [int(candidate.metric_rank) for candidate in candidates] or [0]
        )
        with open_text(matrix_path) as handle:
            next(handle, None)
            for raw_line in handle:
                if not pending:
                    break
                fields = raw_line.rstrip("\n").split("\t")
                if variant_idx >= len(fields):
                    continue
                variant = str(fields[variant_idx]).strip()
                key = canonical_variant_key(variant)
                if key not in pending:
                    continue
                candidate = Candidate(
                    metric_rank=next_metric_rank + len(recovered) + 1,
                    variant_id=f"solid_somatic|{len(recovered) + 1:06d}|{variant}",
                    variant=variant,
                    variant_type="solid_somatic",
                    source="solid_somatic",
                    energy_z_score=0.0,
                    energy_distance=1.0,
                    n_alt_position="",
                    m_wt_position="",
                    solid_somatic=True,
                )
                assign_counts(candidate, fields, output_to_source_col)
                if candidate.depth.size == 0:
                    continue
                recovered.append(candidate)
                pending.remove(key)
    if pending:
        raise SystemExit(
            "Solid-somatic variants were not found with usable depth in the raw variation matrix: "
            + ",".join(sorted(pending))
        )
    positive_weights = np.asarray(
        [candidate.weight for candidate in candidates if candidate.weight > 0.0],
        dtype=np.float64,
    )
    fallback_weight = (
        float(np.median(positive_weights)) if positive_weights.size else 1.0
    )
    for candidate in recovered:
        candidate.seed_weight = fallback_weight
        candidate.weight = fallback_weight
    candidates.extend(recovered)
    return {
        "solid_somatic_effective_count": len(requested),
        "solid_somatic_matched_encode_candidates_count": len(existing_by_key),
        "solid_somatic_recovered_raw_count": len(recovered),
    }


def load_counts_from_matrix(
    *,
    matrix_path: str | Path,
    source: str,
    candidates: list[Candidate],
    output_spots: list[str],
) -> None:
    header, variant_idx, spot_start = matrix_header(matrix_path)
    source_spots = [norm_pixel_name(x) for x in header[spot_start:]]
    source_col_by_spot = {spot: idx for idx, spot in enumerate(source_spots, start=spot_start)}
    output_to_source_col = [source_col_by_spot.get(norm_pixel_name(spot), -1) for spot in output_spots]

    queues: dict[str, Deque[int]] = defaultdict(deque)
    for idx, candidate in enumerate(candidates):
        if candidate.source == source:
            queues[strip_mm_variant_prefix(candidate.variant) if source == "mm" else candidate.variant].append(idx)
    if not queues:
        return
    remaining = sum(len(queue) for queue in queues.values())

    with open_text(matrix_path) as handle:
        next(handle, None)
        for raw_line in handle:
            if remaining <= 0:
                break
            fields = raw_line.rstrip("\n").split("\t")
            if variant_idx >= len(fields):
                continue
            variant = fields[variant_idx]
            queue = queues.get(variant)
            if not queue:
                continue
            candidate_idx = queue.popleft()
            remaining -= 1
            assign_counts(candidates[candidate_idx], fields, output_to_source_col)


def load_candidate_counts(
    candidates: list[Candidate],
    matrix_path: str | Path,
    mm_matrix_path: str | None,
) -> list[str]:
    header, _, spot_start = matrix_header(matrix_path)
    output_spots = header[spot_start:]
    load_counts_from_matrix(
        matrix_path=matrix_path,
        source="normal",
        candidates=candidates,
        output_spots=output_spots,
    )
    if any(candidate.source == "vafrank" for candidate in candidates):
        load_counts_from_matrix(
            matrix_path=matrix_path,
            source="vafrank",
            candidates=candidates,
            output_spots=output_spots,
        )
    if any(candidate.source == "mm" for candidate in candidates):
        if not mm_matrix_path:
            raise SystemExit("Metric contains multimapping candidates but --mm-matrix was not provided.")
        load_counts_from_matrix(
            matrix_path=mm_matrix_path,
            source="mm",
            candidates=candidates,
            output_spots=output_spots,
        )
    kept = [candidate for candidate in candidates if candidate.depth.size > 0]
    missing = len(candidates) - len(kept)
    if missing:
        print(f"[WARN] train candidates missing from source matrices: {missing}", file=sys.stderr)
    candidates[:] = kept
    if not candidates:
        raise SystemExit("No train candidates had matrix read counts.")
    return output_spots


def write_somatic_matrix(path: str | Path, candidates: list[Candidate], output_spots: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open_write_text(path) as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["Variation", *output_spots])
        for candidate in candidates:
            cells = [""] * len(output_spots)
            for spot_idx, alt, depth in zip(
                candidate.spot_idx.tolist(),
                candidate.alt.tolist(),
                candidate.depth.tolist(),
            ):
                cells[int(spot_idx)] = f"{int(round(alt))}/{int(round(depth))}"
            writer.writerow([candidate.variant_id, *cells])


def write_variant_list(
    path: str | Path,
    candidates: list[Candidate],
    *,
    rank_col: str,
    include_weight: bool = False,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        header = [rank_col, "variant_id", "variant"]
        if include_weight:
            header.extend(["null_distribution_mean", "null_distribution_sd", "weight"])
        writer.writerow(header)
        for rank, candidate in enumerate(candidates, start=1):
            row = [rank, candidate.variant_id, candidate.variant]
            if include_weight:
                row.extend(
                    [
                        f"{candidate.null_distribution_mean:.12g}",
                        f"{candidate.null_distribution_sd:.12g}",
                        f"{candidate.weight:.12g}",
                    ]
                )
            writer.writerow(row)


def run_embedding(
    *,
    args: argparse.Namespace,
    somatic_matrix: str | Path,
    embedding_out: str | Path,
    sample_id: str,
) -> dict:
    if not args.exp_mat and not args.spot_meta_tsv:
        raise SystemExit("The default encode embedding requires expression or spatial inputs.")
    cmd = [
        sys.executable,
        str(args.embedding_script),
        "--output-dir",
        str(args.iteration_dir),
        "--sample-id",
        str(sample_id),
        "--embedding-tsv-out",
        str(embedding_out),
        "--seed",
        str(args.seed),
        "--somatic-file",
        str(somatic_matrix),
        "--somatic-weight-tsv",
        str(args.weight_tsv),
        "--encoder4encode",
        str(args.encoder4encode),
        "--ed-normalization4encode",
        str(args.ed_normalization),
        "--max-epochs",
        str(args.embedding_max_epochs if args.embedding_max_epochs is not None else args.max_iterations),
        "--lr",
        str(args.embedding_lr),
        "--max-grad-norm",
        str(args.embedding_max_grad_norm),
        "--device",
        str(args.device),
        "--threads",
        str(max(1, int(args.threads))),
        "--exclude_mitoembed",
    ]
    if args.exp_mat:
        cmd.extend(["--exp-mat", str(args.exp_mat)])
    if args.spot_meta_tsv:
        cmd.extend(["--spot-meta-tsv", str(args.spot_meta_tsv)])
    if args.patho_img:
        cmd.extend(["--patho-img", str(args.patho_img)])
    print(
        f"[INFO] Run encode embedding with encoder={args.encoder4encode}:",
        " ".join(cmd),
        flush=True,
    )
    subprocess.run(cmd, check=True)
    with open(str(embedding_out) + ".metadata.json") as handle:
        metadata = json.load(handle)
    if (len(metadata["modalities"]) > 1 or args.encoder4encode in {"multiview", "multiview_mut"}) and int(metadata.get("neural_network_epochs", 0)) <= 0:
        raise RuntimeError("Encode requested neural-network training but it did not run.")
    return metadata


def load_embedding_matrix(
    embedding_tsv: str | Path,
    output_spots: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    rows: dict[str, list[float]] = {}
    with open_text(embedding_tsv) as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise SystemExit(f"Embedding TSV has no feature columns: {embedding_tsv}")
        for row in reader:
            if len(row) < 2:
                continue
            try:
                values = [float(x) for x in row[1:]]
            except ValueError:
                continue
            rows[norm_pixel_name(row[0])] = values
    matrix_to_graph = np.full(len(output_spots), -1, dtype=np.int32)
    vectors: list[list[float]] = []
    for matrix_idx, spot in enumerate(output_spots):
        key = norm_pixel_name(spot)
        if key not in rows:
            continue
        matrix_to_graph[matrix_idx] = len(vectors)
        vectors.append(rows[key])
    if len(vectors) < 2:
        raise SystemExit(f"Fewer than two matrix spots matched embedding: {embedding_tsv}")
    embedding = np.asarray(vectors, dtype=np.float64)
    return matrix_to_graph, embedding


def update_candidate_powers(
    candidates: Sequence[Candidate],
    embedding_tsv: str | Path,
    output_spots: list[str],
    device: str,
    *,
    update_weight: bool = True,
) -> None:
    import torch
    from spVarpy.model import read_event_energy_distance_from_distances

    matrix_to_graph, embedding = load_embedding_matrix(embedding_tsv, output_spots)
    embedding = embedding.astype(np.float32, copy=False)
    z_t = torch.tensor(embedding, dtype=torch.float32, device=device)
    with torch.no_grad():
        distance = torch.cdist(z_t, z_t)
    for candidate in candidates:
        graph_idx = matrix_to_graph[candidate.spot_idx]
        keep = graph_idx >= 0
        if not bool(np.any(keep)):
            candidate.power = float("-inf")
            if bool(update_weight):
                candidate.weight = 1e-6
            continue
        alt = np.zeros((1, embedding.shape[0]), dtype=np.float32)
        wt = np.zeros_like(alt)
        kept_graph = graph_idx[keep]
        kept_alt = candidate.alt[keep].astype(np.float32, copy=False)
        kept_depth = candidate.depth[keep].astype(np.float32, copy=False)
        np.add.at(alt[0], kept_graph, kept_alt)
        np.add.at(wt[0], kept_graph, np.maximum(kept_depth - kept_alt, 0.0))
        with torch.no_grad():
            ed = float(
                read_event_energy_distance_from_distances(
                    torch.tensor(alt, dtype=torch.float32, device=device),
                    torch.tensor(wt, dtype=torch.float32, device=device),
                    z_t,
                    distance,
                )[0].cpu()
            )
        if candidate.null_calibration_mode == "fixed_spatial_reference":
            power = (ed - float(candidate.null_distribution_mean)) / float(candidate.null_distribution_sd)
        else:
            power = ed
        candidate.power = float(power) if math.isfinite(power) else float("-inf")
        if bool(update_weight):
            candidate.weight = max(candidate.power, 1e-6) if math.isfinite(candidate.power) else 1e-6


def load_effective_training_calibration(
    candidates: Sequence[Candidate], embedding_tsv: str | Path, *, trained: bool,
) -> str:
    """Use only the calibration actually consumed by this embedding's trainer."""
    evidence = Path(str(embedding_tsv) + ".training_null.tsv")
    metadata_path = Path(str(evidence) + ".metadata.json")
    if not evidence.is_file() or not metadata_path.is_file():
        raise SystemExit(f"Missing actual training calibration sidecar for {embedding_tsv}")
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    digest = hashlib.sha256()
    with Path(embedding_tsv).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if metadata.get("embedding_sha256") != digest.hexdigest():
        raise SystemExit("Training calibration belongs to a different embedding file.")
    mode = metadata.get("null_calibration_mode")
    if isinstance(mode, str) and mode.startswith("fixed_spatial_reference_"):
        mode = "fixed_spatial_reference"
    allowed = {"fixed_spatial_reference", "raw_energy_no_spatial_reference", "not_applicable_autoencoder"}
    if mode not in allowed | {"not_trained_single_modality"} or trained != (mode in allowed):
        raise SystemExit(f"Training calibration mode is inconsistent with neural-network execution: {mode}")
    with evidence.open() as handle:
        records = list(csv.DictReader(handle, delimiter="\t"))
    by_id = {row["variant_id"]: row for row in records}
    if len(by_id) != len(records) or metadata.get("n_variants") != len(records):
        raise SystemExit("Training calibration variant IDs/count are inconsistent.")
    eligible_ids = {candidate.variant_id for candidate in candidates if candidate.training_eligible}
    uses_variants = trained and mode != "not_applicable_autoencoder"
    if (uses_variants and set(by_id) != eligible_ids) or (not uses_variants and by_id):
        raise SystemExit("Training calibration variant IDs differ from the actual training pool.")
    for candidate in candidates:
        candidate.null_distribution_mean = candidate.null_distribution_sd = float("nan")
        candidate.null_calibration_mode = "not_used_for_training"
        if mode == "not_applicable_autoencoder":
            candidate.null_calibration_mode = str(mode)
        elif not trained:
            candidate.null_calibration_mode = "not_trained_single_modality"
        elif candidate.variant_id in by_id:
            row = by_id[candidate.variant_id]
            if not math.isclose(parse_float(row.get("weight")), candidate.weight, rel_tol=1e-6, abs_tol=1e-12):
                raise SystemExit(f"Training calibration weights differ for {candidate.variant_id}")
            candidate.null_calibration_mode = str(mode)
            if mode == "fixed_spatial_reference":
                mean, sd = parse_float(row.get("null_distribution_mean")), parse_float(row.get("null_distribution_sd"))
                if not math.isfinite(mean) or not math.isfinite(sd) or sd <= 0:
                    raise SystemExit(f"Invalid actual training null for {candidate.variant_id}")
                candidate.null_distribution_mean, candidate.null_distribution_sd = mean, sd
    return str(mode)


def run_embedding_cluster_plot(args: argparse.Namespace, iteration_dir: Path) -> tuple[Path | None, Path | None]:
    if not args.spot_meta_tsv:
        return None, None
    cluster_counts = "5,15,20,30"
    suffix = cluster_counts.replace(",", "_")
    figure_path = iteration_dir / f"{args.sample_id}_train_embedding_clusters_k{suffix}.png"
    labels_path = iteration_dir / f"{args.sample_id}_train_embedding_clusters_k{suffix}.tsv"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "viz" / "drawEmbeddingClusterPanels.py"),
        "--embedding-tsv",
        str(args.final_embedding),
        "--spot-meta-tsv",
        str(args.spot_meta_tsv),
        "--sample-id",
        str(args.sample_id),
        "--out-dir",
        str(iteration_dir),
        "--cluster-counts",
        cluster_counts,
        "--knn-k",
        str(args.knn_k),
        "--seed",
        str(args.seed),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail_lines = [line for line in (proc.stderr + "\n" + proc.stdout).splitlines() if line.strip()]
        detail = detail_lines[-1] if detail_lines else "unknown error"
        print(f"[WARN] train embedding cluster plots skipped: {detail}", file=sys.stderr)
        return None, None
    if not figure_path.is_file() or not labels_path.is_file():
        print("[WARN] train embedding cluster plots skipped: expected outputs were not created", file=sys.stderr)
        return None, None
    return figure_path, labels_path


def build_predict_variant_sets(
    candidates: Sequence[Candidate],
    initial_variants: Sequence[Candidate] | None = None,
    top_n: int = defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
) -> tuple[list[Candidate], list[Candidate]]:
    if initial_variants is None:
        raise SystemExit("Predict initial variants must be supplied explicitly.")
    vaf_ranked = sorted(
        [candidate for candidate in candidates if candidate.source == "vafrank"],
        key=lambda candidate: int(candidate.metric_rank),
    )
    non_vaf_ranked = sorted(
        [candidate for candidate in candidates if candidate.source != "vafrank"],
        key=lambda candidate: int(candidate.metric_rank),
    )

    seen: set[str] = set()
    initial: list[Candidate] = []
    for candidate in initial_variants:
        if candidate.variant in seen:
            continue
        initial.append(candidate)
        seen.add(candidate.variant)
    if not initial:
        raise SystemExit("Predict initial variant list is empty.")
    admission_pool = [
        candidate for candidate in vaf_ranked + non_vaf_ranked
        if int(candidate.best_source_rank or candidate.metric_rank) <= top_n
    ]
    solid_somatic_pool = [candidate for candidate in candidates if candidate.solid_somatic]

    candidate_only: list[Candidate] = []
    for candidate in admission_pool + solid_somatic_pool:
        if candidate.variant in seen:
            continue
        candidate_only.append(candidate)
        seen.add(candidate.variant)
    return initial, candidate_only


def write_predict_matrices(
    *,
    args: argparse.Namespace,
    candidates: Sequence[Candidate],
    output_spots: list[str],
    initial_variants: Sequence[Candidate] | None = None,
) -> tuple[list[Candidate], list[Candidate]]:
    initial, candidate_only = build_predict_variant_sets(
        candidates, initial_variants=initial_variants,
        top_n=args.admission_top_n)
    write_somatic_matrix(args.final_matrix, initial, output_spots)
    write_variant_list(args.final_list, initial, rank_col="train_rank")
    write_somatic_matrix(args.candidate_somatic_matrix, candidate_only, output_spots)
    write_variant_list(args.candidate_list, candidate_only, rank_col="candidate_rank")
    return initial, candidate_only


def write_weight_tsv(path: str | Path, candidates: list[Candidate], selected: set[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    selected_rank = {candidate.variant_id: idx + 1 for idx, candidate in enumerate(sorted(
        [c for c in candidates if c.variant_id in selected],
        key=lambda c: (c.power, c.weight, c.energy_z_score),
        reverse=True,
    ))}
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "variant_id",
                "variant",
                "type",
                "source",
                "metric_rank",
                "spatial_rank",
                "vafrank_rank",
                "combined_rank",
                "rank_prior_score",
                "solid_somatic",
                "seed_weight",
                "weight",
                "power",
                "selected",
                "final_rank",
                "covered_positions",
                "energy_z_score",
                "energy_distance",
                "null_distribution_mean",
                "null_distribution_sd",
                "n_alt_position",
                "m_wt_position",
                "training_eligible",
                "qc_status",
                "null_calibration_mode",
            ]
        )
        for candidate in sorted(candidates, key=lambda c: (c.power, c.weight, c.energy_z_score), reverse=True):
            writer.writerow(
                [
                    candidate.variant_id,
                    candidate.variant,
                    candidate.variant_type,
                    candidate.source,
                    candidate.metric_rank,
                    "" if candidate.spatial_rank is None else candidate.spatial_rank,
                    "" if candidate.vafrank_rank is None else candidate.vafrank_rank,
                    "" if candidate.combined_rank is None else candidate.combined_rank,
                    f"{candidate.rank_prior_score:.12g}",
                    int(candidate.solid_somatic),
                    f"{candidate.seed_weight:.12g}",
                    f"{candidate.weight:.12g}",
                    f"{candidate.power:.12g}",
                    int(candidate.variant_id in selected),
                    selected_rank.get(candidate.variant_id, ""),
                    int(candidate.depth.size),
                    f"{candidate.energy_z_score:.12g}",
                    f"{candidate.energy_distance:.12g}",
                    f"{candidate.null_distribution_mean:.12g}",
                    f"{candidate.null_distribution_sd:.12g}",
                    candidate.n_alt_position,
                    candidate.m_wt_position,
                    int(candidate.training_eligible),
                    candidate.qc_status,
                    candidate.null_calibration_mode,
                ]
            )


def main() -> int:
    args = parse_args()
    if args.candidate_top_n < 1:
        raise SystemExit("--candidate-top-n must be positive.")
    if args.admission_top_n < 1:
        raise SystemExit("--admission-top-n must be positive.")
    if args.candidate_top_n < args.admission_top_n:
        raise SystemExit("--candidate-top-n must cover --admission-top-n; enlarge the scan or explicitly reduce admission.")
    iteration_dir = Path(args.iteration_dir)
    iteration_dir.mkdir(parents=True, exist_ok=True)
    args.iteration_dir = str(iteration_dir)

    if not args.exp_mat and not args.spot_meta_tsv:
        raise SystemExit(
            "encode requires expression or spatial inputs; use --encoder4encode multiview_mut "
            "to include mutation features alongside those inputs."
        )
    has_spatial_metric = bool(args.variant_metric and args.spot_meta_tsv)

    solid_germline = load_solid_variant_list(
        args.solid_germline_list, option_name="--solid_germline_list"
    )
    solid_somatic = load_solid_variant_list(
        args.solid_somatic_list, option_name="--solid_somatic_list"
    )
    solid_conflicts = set(solid_germline).intersection(solid_somatic)
    effective_solid_somatic = {
        key: value
        for key, value in solid_somatic.items()
        if key not in solid_conflicts
    }
    if solid_conflicts:
        print(
            "[WARN] Variants present in both solid lists are excluded; "
            "solid germline takes precedence: " + ",".join(sorted(solid_conflicts)),
            file=sys.stderr,
        )
    if args.variant_quality_tsv and Path(args.variant_quality_tsv).is_file():
        with open_text(args.variant_quality_tsv) as handle:
            validate_rank_scope(list(csv.DictReader(handle, delimiter="\t")),
                                "joint" if args.multi_mapping4lineage else "exclude",
                                args.variant_quality_tsv)
    quality_failures = load_variant_quality_failures(args.variant_quality_tsv)
    annotations = load_training_annotations(args.variant_metric, args.annotated_vcf)
    qc_evidence = load_qc_evidence(args.variant_quality_tsv)
    spatial_candidates: list[Candidate] = []
    vaf_candidates: list[Candidate] = []
    if args.variant_metric:
        spatial_candidates = load_candidates(
            args.variant_metric,
            {},
            include_multimapping=bool(args.multi_mapping4lineage),
            skip_multimapping_quality=bool(args.multi_mapping4lineage),
            apply_filters=False,
            top_n=args.candidate_top_n,
        )
    if args.vafrank_top_variants:
        vaf_path = Path(args.vafrank_top_variants)
        if vaf_path.is_file():
            vaf_candidates = load_vafrank_candidates(
                vaf_path,
                {},
                include_multimapping=bool(args.multi_mapping4lineage),
                apply_filters=False,
                top_n=args.candidate_top_n,
            )
            if vaf_candidates:
                print(f"[INFO] Added vafrank train candidates: {len(vaf_candidates)}", flush=True)
        else:
            print(f"[WARN] Skip vafrank train candidates: missing {vaf_path}", file=sys.stderr)
    removed_germline_keys = {canonical_variant_key(c.variant) for c in spatial_candidates + vaf_candidates
                             if canonical_variant_key(c.variant) in solid_germline}
    if removed_germline_keys:
        print(
            f"[INFO] encode hard-excluded solid germline variants: {len(removed_germline_keys)}",
            flush=True,
        )
    candidates = list(spatial_candidates) + list(vaf_candidates)
    if not candidates:
        raise SystemExit("encode requires variant candidates from a spatial metric or VAF ranking.")
    candidates, rank_missing_values = combine_candidate_rank_priors(
        spatial_candidates, vaf_candidates,
        top_n=args.candidate_top_n, rank_prior_k=defaults.RRF_OFFSET,
    )
    raw_union_count = len(candidates)
    candidates, filter_counts = filter_training_candidates(
        candidates, annotations=annotations, qc_evidence=qc_evidence,
        quality_failures=quality_failures, excluded_germline=set(solid_germline),
        require_qc=bool(args.require_qc),
    )
    print(f"[INFO] raw-top{args.candidate_top_n} union={raw_union_count}, eligible={len(candidates)}, "
          f"excluded={filter_counts}; fixed RRF weights after candidate top-up", flush=True)
    training_ids = {candidate.variant_id for candidate in candidates}
    solid_somatic_audit = apply_solid_somatic_candidates(
        candidates,
        matrix_path=args.matrix,
        requested=effective_solid_somatic,
    )
    solid_variant_audit = {
        "solid_germline_list": (
            None if args.solid_germline_list is None else str(args.solid_germline_list)
        ),
        "solid_somatic_list": (
            None if args.solid_somatic_list is None else str(args.solid_somatic_list)
        ),
        "solid_germline_requested_count": len(solid_germline),
        "solid_germline_removed_candidate_count": len(removed_germline_keys),
        "solid_germline_unmatched_candidate_count": len(
            set(solid_germline).difference(removed_germline_keys)
        ),
        "solid_somatic_requested_count": len(solid_somatic),
        **solid_somatic_audit,
        "solid_list_conflict_count": len(solid_conflicts),
        "solid_list_conflict_rule": "solid_germline_precedence",
    }
    args._solid_variant_audit = solid_variant_audit
    output_spots = load_candidate_counts(candidates, args.matrix, args.mm_matrix)
    training_candidates = [candidate for candidate in candidates if candidate.variant_id in training_ids]
    if not training_candidates:
        raise SystemExit("No qualified training candidates have source-matrix counts.")
    weight_total = sum(candidate.weight for candidate in training_candidates)
    for candidate in training_candidates:
        candidate.seed_weight = candidate.weight = candidate.weight / weight_total
    args._candidate_filter_audit = {
        "raw_top_union_count": raw_union_count, "candidate_filter_counts": filter_counts,
        "training_candidate_count": len(training_candidates),
        "eligible_candidate_count": len(training_candidates),
        "forced_downstream_only_count": len(candidates) - len(training_candidates),
        "variant_sampling": "none", "variant_weights": "fixed_rrf",
        "training_top_n_per_ranking": int(args.candidate_top_n),
        "admission_top_n_per_ranking": int(args.admission_top_n),
        "rrf_offset": defaults.RRF_OFFSET,
        "rrf_formula": "sum_source[1/(3+filled_source_rank)]",
        "training_qc_required": bool(args.require_qc),
        "training_qc_unchecked_count": sum(c.qc_status == "NOT_EVALUATED" for c in training_candidates),
        "training_mm_qc_skipped_count": sum(c.source == "mm" for c in training_candidates),
    }
    candidate_sources = {candidate.source for candidate in candidates}
    quality_initial_ranked: list[str] = []
    quality_spatial_ranked: list[str] = []
    quality_vafrank_ranked: list[str] = []
    quality_initial_variants: list[Candidate] = []
    quality_initial_missing: list[str] = []
    if has_spatial_metric:
        if args.require_qc:
            (
                quality_initial_ranked,
                quality_spatial_ranked,
                quality_vafrank_ranked,
            ) = load_quality_ranked_initial_variants(
                args.variant_quality_tsv,
                spatial_top_n=defaults.SPATIAL_INITIAL_TOP_N,
                vafrank_top_n=defaults.VAFRANK_INITIAL_TOP_N if vaf_candidates else 0,
                excluded_variant_keys=set(solid_germline),
                allowed_variant_keys={("mm|" if c.source == "mm" or c.variant.startswith("mm_") else "") + canonical_variant_key(c.variant) for c in training_candidates},
            )
            quality_initial_variants, quality_initial_missing = match_initial_variants_by_quality_rank(
                training_candidates,
                quality_initial_ranked,
            )
            initial_rank_source = "QC PASS ranks"
        else:
            quality_initial_variants, spatial_initial, vafrank_initial = select_optional_qc_initial_variants(
                training_candidates, rank_missing_values,
                spatial_top_n=defaults.SPATIAL_INITIAL_TOP_N,
                vafrank_top_n=defaults.VAFRANK_INITIAL_TOP_N if vaf_candidates else 0,
            )
            quality_initial_ranked = [candidate.variant for candidate in quality_initial_variants]
            quality_spatial_ranked = [candidate.variant for candidate in spatial_initial]
            quality_vafrank_ranked = [candidate.variant for candidate in vafrank_initial]
            initial_rank_source = "filtered original ranks (read-QC disabled; unchecked is not PASS)"
        if quality_initial_missing:
            preview = ",".join(quality_initial_missing[:20])
            raise SystemExit(
                "QC-ranked predict initial variants missing from train candidates: "
                f"{len(quality_initial_missing)} ({preview})"
            )
        print(
            f"[INFO] Spatial predict initial variants from {initial_rank_source}: "
            f"rank_spatial_top{defaults.SPATIAL_INITIAL_TOP_N}={len(quality_spatial_ranked)} "
            f"genome_rank_vafrank_top{defaults.VAFRANK_INITIAL_TOP_N}={len(quality_vafrank_ranked)} "
            f"unique_initial={len(quality_initial_variants)}",
            flush=True,
        )
    else:
        quality_initial_variants = select_vafrank_only_initial_variants(training_candidates)
        quality_initial_ranked = [candidate.variant for candidate in quality_initial_variants]
        quality_vafrank_ranked = list(quality_initial_ranked)
        print(
            f"[INFO] Non-spatial multimodal predict initial variants from VAF ranking: "
            f"{len(quality_initial_variants)}",
            flush=True,
        )
    seed_matrix = iteration_dir / f"{args.sample_id}_iter000_seed_somatic.mat.gz"
    seed_list = iteration_dir / f"{args.sample_id}_iter000_seed_variants.tsv"
    summary_json = iteration_dir / f"{args.sample_id}_train_iteration_summary.json"

    if args.exp_mat or args.spot_meta_tsv:
        from spVarpy.trainer import resolve_torch_device

        embedding_candidates = list(training_candidates)
        embedding_candidate_ids = {candidate.variant_id for candidate in embedding_candidates}
        write_somatic_matrix(seed_matrix, embedding_candidates, output_spots)
        write_variant_list(seed_list, embedding_candidates, rank_col="seed_rank", include_weight=True)
        write_weight_tsv(args.weight_tsv, candidates, embedding_candidate_ids)
        embedding_metadata = run_embedding(
            args=args,
            somatic_matrix=seed_matrix,
            embedding_out=args.final_embedding,
            sample_id=args.sample_id,
        )
        calibration_mode = load_effective_training_calibration(
            candidates, args.final_embedding,
            trained=int(embedding_metadata["neural_network_epochs"]) > 0,
        )

        power_device = resolve_torch_device(args.device)
        update_candidate_powers(
            candidates,
            args.final_embedding,
            output_spots,
            power_device,
            update_weight=False,
        )
        initial, candidate_only = write_predict_matrices(
            args=args,
            candidates=candidates,
            output_spots=output_spots,
            initial_variants=quality_initial_variants,
        )
        # Build requires a matrix row for every training_eligible candidate; demote those not written to the predict matrices.
        predict_matrix_ids = {candidate.variant_id for candidate in initial}
        predict_matrix_ids.update(candidate.variant_id for candidate in candidate_only)
        not_admitted = [
            candidate for candidate in candidates
            if candidate.training_eligible and candidate.variant_id not in predict_matrix_ids
        ]
        for candidate in not_admitted:
            candidate.training_eligible = False
        if not_admitted:
            print(
                f"[INFO] {len(not_admitted)} QC-eligible candidates fall outside the predict "
                f"matrices (admission top {args.admission_top_n}) and are not passed to build."
            )
        selected = list(initial)
        selected_ids = {candidate.variant_id for candidate in selected}
        write_weight_tsv(args.weight_tsv, candidates, selected_ids)
        cluster_figure, cluster_labels = run_embedding_cluster_plot(args, iteration_dir)
        if cluster_figure is not None and cluster_labels is not None:
            print(f"[INFO] train embedding cluster grid: {cluster_figure}")
            print(f"[INFO] train embedding cluster labels: {cluster_labels}")
        summary = {
            "sample_id": args.sample_id,
            **solid_variant_audit,
            **args._candidate_filter_audit,
            "training_candidate_count": len(embedding_candidates) if embedding_metadata["mutation_supervision_used"] else 0,
            "candidate_count": len(candidates),
            "predict_initial_count": len(initial),
            "predict_candidate_count": len(candidate_only),
            "predict_not_admitted_count": len(not_admitted),
            "candidate_source_count": len(candidate_sources),
            "candidate_sources": sorted(candidate_sources),
            "spatial_train_top_n_per_source": int(args.candidate_top_n),
            "spatial_rank_prior": "sum_source[1/(3+filled_source_rank)]",
            "spatial_rank_missing_rule": "per_source_max_retained_rank_plus_1",
            "spatial_rank_missing_values": rank_missing_values,
            "predict_initial_source": (
                ((f"variant_quality_pass_rank_spatial{defaults.SPATIAL_INITIAL_TOP_N}"
                  f"_genome_rank_vafrank{defaults.VAFRANK_INITIAL_TOP_N}") if args.require_qc
                 else (f"filtered_raw_rank_spatial{defaults.SPATIAL_INITIAL_TOP_N}"
                       f"_genome_rank_vafrank{defaults.VAFRANK_INITIAL_TOP_N}_qc_optional"))
                if has_spatial_metric
                else f"vafrank_only_pass_genome_top{defaults.VAFRANK_INITIAL_TOP_N}"
            ),
            "predict_initial_spatial_top_n": int(defaults.SPATIAL_INITIAL_TOP_N),
            "predict_initial_vafrank_top_n": int(defaults.VAFRANK_INITIAL_TOP_N),
            "predict_initial_qc_required": bool(args.require_qc),
            "predict_initial_ranked_count": len(quality_initial_ranked),
            "predict_initial_quality_ranked_count": len(quality_initial_ranked) if args.require_qc else 0,
            "predict_initial_quality_spatial_count": len(quality_spatial_ranked) if args.require_qc else 0,
            "predict_initial_quality_vafrank_count": len(quality_vafrank_ranked) if args.require_qc else 0,
            "predict_initial_quality_missing_count": len(quality_initial_missing),
            "selected_count": len(selected),
            "iterations": 0,
            "stop_reason": (
                "multimodal_training_complete"
                if embedding_metadata["neural_network_epochs"] > 0
                else "single_input_embedding_no_fusion"
            ),
            "encoder": args.encoder4encode,
            "mutation_profile_variant_count": embedding_metadata["mutation_profile_variant_count"],
            "embedding_mode": embedding_metadata["embedding_mode"],
            "mutation_embedding_used": embedding_metadata["mutation_embedding_used"],
            "mutation_supervision_used": embedding_metadata["mutation_supervision_used"],
            "neural_network_epochs": embedding_metadata["neural_network_epochs"],
            "input_embedding_count": len(embedding_metadata["modalities"]),
            "null_calibration_mode": calibration_mode,
            "outputs": {
                "seed_matrix": str(seed_matrix),
                "seed_list": str(seed_list),
                "base_seed_embedding": None,
                "seed_embedding": None,
                "trace_tsv": None,
                "training_loss_tsv": embedding_metadata["training_loss_tsv"],
                "training_null_tsv": str(args.final_embedding) + ".training_null.tsv",
                "vafrank_top_variants": None if not args.vafrank_top_variants else str(args.vafrank_top_variants),
                "weight_tsv": str(args.weight_tsv),
                "candidate_somatic_matrix": str(args.candidate_somatic_matrix),
                "candidate_list": str(args.candidate_list),
                "final_matrix": str(args.final_matrix),
                "final_list": str(args.final_list),
                "final_embedding": str(args.final_embedding),
                "embedding_cluster_grid": None if cluster_figure is None else str(cluster_figure),
                "embedding_cluster_labels": None if cluster_labels is None else str(cluster_labels),
            },
        }
        with open(summary_json, "w") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        print(f"[INFO] spatial train predict initial variants={len(initial)} candidate variants={len(candidate_only)}")
        print(f"[INFO] train final embedding: {args.final_embedding}")
        print(f"[INFO] train variant weights: {args.weight_tsv}")
        return 0
    raise SystemExit("encode received an unsupported embedding input combination.")


if __name__ == "__main__":
    raise SystemExit(main())
