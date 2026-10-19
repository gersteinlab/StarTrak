#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spVarpy import defaults
from utils import detect_pixel_start, norm_pixel_name


AUTOSOMAL_WT_DEPTH_SCALE = 3.0
AUTOSOMAL_ALT_COUNT_SCALE = 3.0
AUTOSOMAL_ALT_AF_EXPONENT = 1.0
TREE_NEIGHBOR_K = int(defaults.env_default("PREDICT_TREE_EMBEDDING_NEIGHBOR_K"))
TREE_DIFFUSION_STRENGTH = float(defaults.env_default("PREDICT_TREE_EMBEDDING_DIFFUSION_STRENGTH"))
TREE_DIFFUSION_STEPS = int(defaults.env_default("PREDICT_TREE_EMBEDDING_DIFFUSION_STEPS"))
TREE_DIFFUSION_SIGMA_MULTIPLIER = float(defaults.env_default("PREDICT_TREE_EMBEDDING_DIFFUSION_SIGMA_MULTIPLIER"))
SPATIAL_PAIRWISE_RANK_PRIOR_IQR_MULTIPLIER = 1.5
SPATIAL_PAIRWISE_RANK_PRIOR_CAP_MEDIAN_MULTIPLIER = 3.0
SPATIAL_HIERARCHY_SHARE = 0.002


@dataclass
class Variant:
    variant_id: str
    variant: str
    list_source: str
    weight: float
    alt: np.ndarray
    depth: np.ndarray
    base_weight: float = 0.0
    best_node: int = -1
    best_branch_size: int = 0
    llr: float = 0.0
    penalty: float = 0.0
    p_in: float = 0.0
    p_out: float = 0.0
    tree_admitted: bool = False
    tree_admission_round: int = 0
    tree_admission_reason: str = ""
    solid_somatic: bool = False


@dataclass
class TreeState:
    linkage_matrix: np.ndarray
    children: dict[int, tuple[int, int]]
    left_child: np.ndarray
    right_child: np.ndarray
    node_sizes: np.ndarray
    root: int


def open_text(path: str | Path) -> TextIO:
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def finite_nonnegative_float(value: float | None, *, name: str, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise SystemExit(f"{name} is required.")
        value = default
    out = float(value)
    if not np.isfinite(out) or out < 0.0:
        raise SystemExit(f"{name} must be a finite non-negative number.")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict-stage tree EM: refine variant admission against a tree built from train embedding."
    )
    parser.add_argument("--embedding-tsv", required=True)
    parser.add_argument("--encode-dir", type=Path, help="Select current build initial variants from saved encode outputs.")
    parser.add_argument("--somatic-matrix")
    parser.add_argument("--candidate-somatic-matrix")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--somatic-weight-tsv", default=None)
    parser.add_argument(
        "--solid-germline-list",
        "--solid_germline_list",
        dest="solid_germline_list",
        default=None,
        help="Variant list that is unconditionally excluded from tree building.",
    )
    parser.add_argument(
        "--solid-somatic-list",
        "--solid_somatic_list",
        dest="solid_somatic_list",
        default=None,
        help="Variant list that bypasses normal admission and is unconditionally used to build the tree.",
    )
    parser.add_argument(
        "--raw-variation-matrix",
        default=None,
        help="Full variation matrix used to recover requested solid-somatic variants absent from encode matrices.",
    )
    parser.add_argument("--min-branch-spots", type=int, default=defaults.PREDICT_MIN_BRANCH_SPOTS)
    parser.add_argument(
        "--tree-method",
        choices=["evidence_weighted_jaccard", "complex_diffusion"],
        default=defaults.PREDICT_TREE_METHOD,
        help=(
            "Tree-building method. evidence_weighted_jaccard uses native observation evidence, "
            "uniform variant priors and no direct embedding-distance term. "
            "Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--tree-linkage-method",
        choices=["average", "complete", "weighted", "spatial_weighted"],
        default=defaults.PREDICT_TREE_LINKAGE_METHOD,
        help=(
            "Hierarchical linkage used to convert distances into a tree. "
            "spatial_weighted uses weighted linkage only when the spatial pairwise-evidence "
            "distance is active, otherwise complete. The same linkage is used throughout "
            "admission and final validation. Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--tree-spatial-distance-mode",
        choices=["none", "pairwise_evidence"],
        default=defaults.PREDICT_TREE_SPATIAL_DISTANCE_MODE,
        help=(
            "Legacy complex_diffusion distance option; evidence_weighted_jaccard always uses "
            "harmonic pair evidence, uniform variant priors and no direct embedding-distance term. "
            "For complex_diffusion, pairwise_evidence "
            "uses the existing candidate-rank prior and normalizes each spot-pair distance by "
            "its harmonic-mean comparable read evidence; it does not consume variant-quality data; "
            "the additional 0.2%% distance term uses column-standardized encode embedding Euclidean distances. "
            "Default: pairwise_evidence."
        ),
    )
    parser.add_argument(
        "--tree-embedding-neighbor-k",
        type=int,
        default=TREE_NEIGHBOR_K,
        help=f"Embedding-neighbor count used by diffusion. Default: {TREE_NEIGHBOR_K}.",
    )
    parser.add_argument(
        "--tree-embedding-diffusion-strength",
        type=float,
        default=TREE_DIFFUSION_STRENGTH,
        help=(
            "Embedding diffusion mixing fraction in [0,1]. "
            f"Default: {TREE_DIFFUSION_STRENGTH:g}."
        ),
    )
    parser.add_argument(
        "--tree-embedding-diffusion-steps",
        type=int,
        default=TREE_DIFFUSION_STEPS,
        help=f"Number of embedding diffusion steps. Default: {TREE_DIFFUSION_STEPS}.",
    )
    parser.add_argument(
        "--tree-embedding-diffusion-sigma-multiplier",
        type=float,
        default=TREE_DIFFUSION_SIGMA_MULTIPLIER,
        help=(
            "Multiplier applied to the median embedding-distance Gaussian bandwidth. "
            f"Default: {TREE_DIFFUSION_SIGMA_MULTIPLIER:g}."
        ),
    )
    parser.add_argument(
        "--tree-variant-locus-window-bp",
        type=int,
        default=defaults.PREDICT_TREE_VARIANT_LOCUS_WINDOW_BP,
        help="Connected same-chromosome SNV window used for dense-locus normalization. Default: %(default)s.",
    )
    parser.add_argument(
        "--tree-variant-locus-normalization-power",
        type=float,
        default=defaults.PREDICT_TREE_VARIANT_LOCUS_NORMALIZATION_POWER,
        help=(
            "For a qualifying locus of size m, each member receives "
            "((minimum_locus_size - 1) / m)^power. Default power: %(default)s (no dense-locus downweighting)."
        ),
    )
    parser.add_argument(
        "--tree-variant-locus-min-size",
        type=int,
        default=defaults.PREDICT_TREE_VARIANT_LOCUS_MIN_SIZE,
        help=(
            "Minimum connected-locus size before downweighting. It has no effect while "
            "normalization power is 0. Default: %(default)s."
        ),
    )
    parser.add_argument("--tree-admission-max-rounds", type=int, default=defaults.PREDICT_TREE_ADMISSION_MAX_ROUNDS)
    parser.add_argument(
        "--genome-detection-alt-prob",
        type=float,
        default=defaults.PREDICT_GENOME_DETECTION_ALT_PROB,
        help="Expected ALT probability used to calibrate WT-only evidence for candidate admission scoring. Default: %(default)s.",
    )
    parser.add_argument(
        "--tree-admission-min-branch-frac", type=float, default=defaults.PREDICT_TREE_ADMISSION_MIN_BRANCH_FRAC,
        help="Minimum candidate branch size is ceil(fraction * cell count), clipped to [3, 15]. Default: %(default)s.",
    )
    parser.add_argument("--tree-admission-min-llr-margin", type=float, default=defaults.PREDICT_TREE_ADMISSION_MIN_LLR_MARGIN)
    parser.add_argument(
        "--tree-admission-margin-reference",
        choices=["fixed", "candidate_mt_q95_auto_global_q95"],
        default=defaults.PREDICT_TREE_ADMISSION_MARGIN_REFERENCE,
    )
    parser.add_argument("--tree-admission-min-p-in", type=float, default=defaults.PREDICT_TREE_ADMISSION_MIN_P_IN)
    parser.add_argument("--tree-admission-min-delta", type=float, default=defaults.PREDICT_TREE_ADMISSION_MIN_DELTA)
    parser.add_argument("--tree-admission-min-ratio", type=float, default=defaults.PREDICT_TREE_ADMISSION_MIN_RATIO)
    parser.add_argument("--tree-admission-max-p-out", type=float, default=defaults.PREDICT_TREE_ADMISSION_MAX_P_OUT)
    parser.add_argument(
        "--tree-admission-policy",
        choices=["single_best", "all_passing_topk", "cumulative"],
        default=defaults.PREDICT_TREE_ADMISSION_POLICY,
        help="Candidate admission policy. cumulative adds all passing candidates and never removes previous admissions; all_passing_topk reselects passing candidates each round, optionally capped; single_best preserves the legacy one-candidate-per-round behavior.",
    )
    parser.add_argument(
        "--tree-admission-max-admitted",
        type=int,
        default=defaults.PREDICT_TREE_ADMISSION_MAX_ADMITTED,
        help="Maximum non-initial candidate variants kept admitted by all_passing_topk; -1 disables the cap.",
    )
    parser.add_argument("--jobs", type=int, default=defaults.STANDALONE_THREADS, help="Worker threads for per-variant predict EM scoring.")
    args = parser.parse_args()
    if args.encode_dir:
        if args.somatic_matrix or args.candidate_somatic_matrix:
            parser.error("--encode-dir cannot be combined with explicit initial/candidate matrices.")
    elif not args.somatic_matrix or not args.candidate_somatic_matrix:
        parser.error("Provide --encode-dir or both --somatic-matrix and --candidate-somatic-matrix.")
    return args


def load_embedding(path: str | Path) -> tuple[list[str], np.ndarray]:
    spots: list[str] = []
    rows: list[list[float]] = []
    with open_text(path) as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise SystemExit(f"Embedding TSV has no feature columns: {path}")
        for row in reader:
            if len(row) < 2:
                continue
            try:
                values = [float(x) for x in row[1:]]
            except ValueError:
                continue
            spots.append(norm_pixel_name(row[0]))
            rows.append(values)
    if len(spots) < 2:
        raise SystemExit(f"Predict EM requires at least two embedding spots: {path}")
    return spots, np.asarray(rows, dtype=np.float64)


def load_embedding_metadata(path: str | Path) -> tuple[dict, str]:
    metadata_path = Path(f"{path}.metadata.json")
    if not metadata_path.is_file():
        return {}, "missing_embedding_metadata"
    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}, "invalid_embedding_metadata"
    if not isinstance(metadata, dict):
        return {}, "invalid_embedding_metadata"
    return metadata, "metadata_loaded"


def parse_cell(value: str) -> tuple[float, float]:
    left, sep, right = str(value).partition("/")
    if sep == "" or left == "" or right == "":
        return 0.0, 0.0
    try:
        alt = float(left)
        depth = float(right)
    except ValueError:
        return 0.0, 0.0
    if depth <= 0.0:
        return 0.0, 0.0
    if alt < 0.0:
        alt = 0.0
    if alt > depth:
        alt = depth
    return alt, depth


def canonical_variant_key(value: str) -> str:
    """Return a stable CHROM:POS:REF:ALT key for list and matrix matching."""
    text = str(value).strip()
    if "|" in text:
        text = text.rsplit("|", 1)[-1].strip()
    parts = text.split(":")
    if len(parts) < 4:
        return ""
    chrom = parts[0].strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    chrom = chrom.upper()
    if chrom in {"M", "MT"}:
        chrom = "MT"
    pos = parts[1].strip()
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


def determine_raw_variant_column(header: list[str], pixel_start: int) -> int:
    lowered = [str(value).strip().lower() for value in header]
    for name in ("variation", "vcfvar"):
        if name in lowered:
            return lowered.index(name)
    return 1 if pixel_start > 1 else 0


def load_requested_raw_variants(
    matrix_path: str | Path,
    kept_spots: list[str],
    requested_keys: set[str],
) -> tuple[list[Variant], set[str]]:
    """Scan the full matrix once and load only missing solid-somatic variants."""
    if not requested_keys:
        return [], set()
    matrix_file = Path(matrix_path).expanduser()
    if not matrix_file.is_file():
        raise SystemExit(f"Raw variation matrix does not exist: {matrix_file}")
    spot_to_out = {spot: idx for idx, spot in enumerate(kept_spots)}
    found: dict[str, Variant] = {}
    with open_text(matrix_file) as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise SystemExit(f"Raw variation matrix is empty: {matrix_file}")
        pixel_start = detect_pixel_start(header)
        if pixel_start >= len(header):
            raise SystemExit(f"Raw variation matrix has no spot columns: {matrix_file}")
        variant_col = determine_raw_variant_column(header, pixel_start)
        raw_spots = [norm_pixel_name(value) for value in header[pixel_start:]]
        raw_to_kept = np.asarray(
            [spot_to_out.get(spot, -1) for spot in raw_spots], dtype=np.int32
        )
        keep_cols = np.flatnonzero(raw_to_kept >= 0)
        if keep_cols.size < 2:
            raise SystemExit("Fewer than two raw-matrix spots matched tree embedding spots.")
        pending = set(requested_keys)
        for row in reader:
            if not row or variant_col >= len(row):
                continue
            variant_raw = str(row[variant_col]).strip()
            key = canonical_variant_key(variant_raw)
            if key not in pending:
                continue
            alt = np.zeros(len(kept_spots), dtype=np.float64)
            depth = np.zeros(len(kept_spots), dtype=np.float64)
            for raw_col in keep_cols.tolist():
                cell_col = pixel_start + raw_col
                value = row[cell_col] if cell_col < len(row) else ""
                ad, dp = parse_cell(value)
                if dp <= 0.0:
                    continue
                kept_idx = int(raw_to_kept[raw_col])
                alt[kept_idx] = ad
                depth[kept_idx] = dp
            if float(depth.sum()) <= 0.0:
                continue
            found[key] = Variant(
                variant_id=f"solid_somatic|{len(found) + 1:06d}|{variant_raw}",
                variant=variant_raw,
                list_source="solid_somatic",
                weight=0.0,
                alt=alt,
                depth=depth,
                solid_somatic=True,
            )
            pending.remove(key)
            if not pending:
                break
    return list(found.values()), set(found)


def apply_solid_variant_overrides(
    variants: list[Variant],
    kept_spots: list[str],
    *,
    germline_list_path: str | Path | None,
    somatic_list_path: str | Path | None,
    raw_variation_matrix_path: str | Path | None,
) -> tuple[list[Variant], dict[str, object]]:
    germline = load_solid_variant_list(
        germline_list_path, option_name="--solid_germline_list"
    )
    somatic = load_solid_variant_list(
        somatic_list_path, option_name="--solid_somatic_list"
    )
    conflicts = set(germline).intersection(somatic)
    effective_somatic_keys = set(somatic).difference(conflicts)
    if conflicts:
        print(
            "[WARN] Variants present in both solid lists are excluded; "
            "solid germline takes precedence: " + ",".join(sorted(conflicts)),
            file=sys.stderr,
        )
    germline_matched_keys = {
        canonical_variant_key(item.variant)
        for item in variants
        if canonical_variant_key(item.variant) in germline
    }
    filtered = [
        item
        for item in variants
        if canonical_variant_key(item.variant) not in germline
    ]

    existing_by_key: dict[str, Variant] = {}
    for item in filtered:
        key = canonical_variant_key(item.variant)
        if key in effective_somatic_keys and key not in existing_by_key:
            existing_by_key[key] = item
    missing_somatic_keys = effective_somatic_keys.difference(existing_by_key)
    recovered: list[Variant] = []
    recovered_keys: set[str] = set()
    if missing_somatic_keys:
        if raw_variation_matrix_path is None or str(raw_variation_matrix_path).strip() == "":
            missing_text = ",".join(sorted(missing_somatic_keys))
            raise SystemExit(
                "Solid-somatic variants are absent from encode matrices and "
                f"--raw-variation-matrix was not provided: {missing_text}"
            )
        recovered, recovered_keys = load_requested_raw_variants(
            raw_variation_matrix_path,
            kept_spots,
            missing_somatic_keys,
        )
        filtered.extend(recovered)
    unresolved = missing_somatic_keys.difference(recovered_keys)
    if unresolved:
        raise SystemExit(
            "Solid-somatic variants were not found with usable depth in the raw variation matrix: "
            + ",".join(sorted(unresolved))
        )
    protected_by_key = dict(existing_by_key)
    for item in recovered:
        protected_by_key[canonical_variant_key(item.variant)] = item
    for key, item in protected_by_key.items():
        if key not in effective_somatic_keys:
            continue
        item.solid_somatic = True
        item.tree_admitted = True
        item.tree_admission_round = 0
        item.tree_admission_reason = "solid_somatic_override"
        item.weight = active_variant_weight(item)
    audit: dict[str, object] = {
        "solid_germline_list": (
            None if germline_list_path is None else str(germline_list_path)
        ),
        "solid_somatic_list": (
            None if somatic_list_path is None else str(somatic_list_path)
        ),
        "solid_germline_requested_count": len(germline),
        "solid_germline_matched_encode_count": len(germline_matched_keys),
        "solid_germline_unmatched_count": len(
            set(germline).difference(germline_matched_keys)
        ),
        "solid_somatic_requested_count": len(somatic),
        "solid_somatic_effective_count": len(effective_somatic_keys),
        "solid_somatic_matched_encode_count": len(existing_by_key),
        "solid_somatic_recovered_raw_count": len(recovered_keys),
        "solid_list_conflict_count": len(conflicts),
        "solid_list_conflict_rule": "solid_germline_precedence",
    }
    return filtered, audit


def load_matrix_variants(
    matrix_path: str | Path,
    embedding_spots: list[str],
    *,
    list_source: str,
    allow_empty: bool = False,
) -> tuple[list[Variant], list[str], np.ndarray]:
    spot_to_out = {spot: idx for idx, spot in enumerate(embedding_spots)}
    variants: list[Variant] = []
    with open_text(matrix_path) as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise SystemExit(f"Somatic matrix has no spot columns: {matrix_path}")
        matrix_spots = [norm_pixel_name(x) for x in header[1:]]
        matrix_to_embedding = np.asarray([spot_to_out.get(spot, -1) for spot in matrix_spots], dtype=np.int32)
        keep_cols = np.flatnonzero(matrix_to_embedding >= 0)
        if keep_cols.size < 2:
            raise SystemExit("Fewer than two somatic-matrix spots matched embedding spots.")
        kept_embedding_idx = matrix_to_embedding[keep_cols]
        kept_spots = [embedding_spots[int(i)] for i in kept_embedding_idx.tolist()]

        for row in reader:
            if not row:
                continue
            variant_id = str(row[0]).strip()
            if not variant_id:
                continue
            alt = np.zeros(len(embedding_spots), dtype=np.float64)
            depth = np.zeros(len(embedding_spots), dtype=np.float64)
            for col in keep_cols.tolist():
                value = row[col + 1] if col + 1 < len(row) else ""
                ad, dp = parse_cell(value)
                if dp <= 0.0:
                    continue
                emb_idx = int(matrix_to_embedding[col])
                alt[emb_idx] = ad
                depth[emb_idx] = dp
            if float(depth.sum()) <= 0.0:
                continue
            variant_parts = variant_id.split("|", 2)
            variant = variant_parts[2] if len(variant_parts) == 3 else variant_id
            variants.append(
                Variant(
                    variant_id=variant_id,
                    variant=variant,
                    list_source=list_source,
                    weight=0.0,
                    alt=alt,
                    depth=depth,
                )
            )
    if not variants and not bool(allow_empty):
        raise SystemExit(f"No variants loaded from somatic matrix: {matrix_path}")
    return variants, kept_spots, kept_embedding_idx


def load_variants(
    matrix_path: str | Path,
    embedding_spots: list[str],
    *,
    candidate_somatic_matrix_path: str | Path,
) -> tuple[list[Variant], list[str], np.ndarray]:
    variants, kept_spots, kept_embedding_idx = load_matrix_variants(
        matrix_path,
        embedding_spots,
        list_source="initial",
    )
    variant_by_id: dict[str, Variant] = {variant.variant_id: variant for variant in variants}

    candidate_variants, _, _ = load_matrix_variants(
        candidate_somatic_matrix_path,
        embedding_spots,
        list_source="candidate",
        allow_empty=True,
    )
    for variant in candidate_variants:
        if variant.variant_id not in variant_by_id:
            variant_by_id[variant.variant_id] = variant
    merged = list(variant_by_id.values())
    for variant in merged:
        variant.alt = variant.alt[kept_embedding_idx]
        variant.depth = variant.depth[kept_embedding_idx]
    return merged, kept_spots, kept_embedding_idx


def load_positive_variant_weights(path: str | Path | None) -> dict[str, float]:
    if path is None or str(path).strip() == "":
        return {}
    weight_path = Path(path)
    if not weight_path.exists():
        return {}
    weights: dict[str, float] = {}
    with open_text(weight_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "weight" not in reader.fieldnames:
            return {}
        key_cols = [col for col in ("variant_id", "variant") if col in reader.fieldnames]
        if not key_cols:
            key_cols = [reader.fieldnames[0]]
        for row in reader:
            try:
                weight = float(row.get("weight", ""))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(weight) or weight <= 0.0:
                continue
            for col in key_cols:
                key = str(row.get(col, "")).strip()
                if key:
                    weights[key] = weight
    return weights


def apply_variant_base_weights(variants: list[Variant], weights: dict[str, float]) -> int:
    if not weights:
        return 0
    matched = 0
    for item in variants:
        weight = weights.get(item.variant_id, weights.get(item.variant, 0.0))
        if np.isfinite(weight) and weight > 0.0:
            item.base_weight = float(weight)
            matched += 1
    return matched


def active_variant_weight(variant: Variant) -> float:
    base_weight = float(variant.base_weight)
    if np.isfinite(base_weight) and base_weight > 0.0:
        return base_weight
    return 1.0


def tree_from_distance(distance: np.ndarray, *, linkage_method: str = "average") -> TreeState:
    n = int(distance.shape[0])
    if n < 2:
        raise ValueError("Tree requires at least two leaves.")
    condensed = squareform(0.5 * (distance + distance.T), checks=False)
    if not np.isfinite(condensed).all():
        raise ValueError("Tree distance contains non-finite values.")
    if float(np.max(condensed, initial=0.0)) <= 1e-12:
        raise ValueError("Tree distance is all zero.")
    method = str(linkage_method).strip().lower()
    if method not in {"average", "complete", "weighted"}:
        raise ValueError("tree linkage method must be 'average', 'complete', or 'weighted'.")
    link = linkage(condensed, method=method)
    return build_tree_state(link, n)


def build_tree_state(link: np.ndarray, n_leaves: int) -> TreeState:
    children: dict[int, tuple[int, int]] = {}
    node_count = int(2 * n_leaves - 1)
    left_child = np.full((node_count,), -1, dtype=np.int32)
    right_child = np.full((node_count,), -1, dtype=np.int32)
    node_sizes = np.ones((node_count,), dtype=np.int32)
    for row_idx, row in enumerate(link):
        node = n_leaves + row_idx
        left = int(row[0])
        right = int(row[1])
        children[node] = (left, right)
        left_child[node] = left
        right_child[node] = right
        node_sizes[node] = int(node_sizes[left]) + int(node_sizes[right])
    root = int(node_count - 1)
    return TreeState(
        linkage_matrix=link,
        children=children,
        left_child=left_child,
        right_child=right_child,
        node_sizes=node_sizes,
        root=root,
    )


def binom_ll(alt: np.ndarray, depth: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return alt * np.log(p) + np.maximum(depth - alt, 0.0) * np.log1p(-p)


def is_mt_variant(variant: Variant) -> bool:
    token = str(variant.variant).split(":", 1)[0].lower()
    return token in {"m", "mt", "chrm", "chrmt", "mitochondria"}


def autosomal_presence_power(
    alt: np.ndarray,
    depth: np.ndarray,
    *,
    genome_detection_alt_prob: float = defaults.PREDICT_GENOME_DETECTION_ALT_PROB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alt_arr = np.maximum(np.asarray(alt, dtype=np.float64), 0.0)
    depth_arr = np.maximum(np.asarray(depth, dtype=np.float64), 0.0)
    observed = depth_arr > 0.0
    present = observed & (alt_arr > 0.0)
    power = np.zeros(depth_arr.shape, dtype=np.float64)
    wt = observed & ~present
    if bool(np.any(wt)):
        scale = max(float(AUTOSOMAL_WT_DEPTH_SCALE), 1e-8)
        # Match P(no ALT) to the equivalent depth at the default ALT probability.
        # At p=0.5 this preserves the existing depth/(depth+3) evidence exactly.
        effective_depth = depth_arr[wt] * (math.log1p(-genome_detection_alt_prob) / math.log(0.5))
        power[wt] = np.clip(effective_depth / (effective_depth + scale), 0.0, 1.0)
    if bool(np.any(present)):
        alt_clipped = np.minimum(alt_arr[present], depth_arr[present])
        af = np.divide(
            alt_clipped,
            depth_arr[present],
            out=np.zeros_like(alt_clipped, dtype=np.float64),
            where=depth_arr[present] > 0.0,
        )
        scale = max(float(AUTOSOMAL_ALT_COUNT_SCALE), 1e-8)
        exponent = max(float(AUTOSOMAL_ALT_AF_EXPONENT), 1e-8)
        power[present] = np.clip((alt_clipped / (alt_clipped + scale)) * np.power(af, exponent), 0.0, 1.0)
    return observed, present, power


def poisson_power_ll(events: np.ndarray, power: np.ndarray, rate: np.ndarray) -> np.ndarray:
    rate = np.clip(np.asarray(rate, dtype=np.float64), 1e-5, 1.0)
    return events * np.log(rate) - rate * power


def reset_variant_score(variant: Variant) -> None:
    variant.best_node = -1
    variant.best_branch_size = 0
    variant.llr = 0.0
    variant.penalty = 0.0
    variant.p_in = 0.0
    variant.p_out = 0.0


def score_vaf_variant_chunk_against_tree(
    chunk: list[Variant],
    tree: TreeState,
    *,
    n_spots: int,
    branch_nodes: np.ndarray,
    branch_sizes: np.ndarray,
) -> None:
    if not chunk:
        return
    for variant in chunk:
        reset_variant_score(variant)
    n_variants = len(chunk)
    node_count = int(tree.node_sizes.size)
    alt_nodes = np.zeros((n_variants, node_count), dtype=np.float64)
    depth_nodes = np.zeros((n_variants, node_count), dtype=np.float64)
    alt_nodes[:, :n_spots] = np.vstack([item.alt for item in chunk]).astype(np.float64, copy=False)
    depth_nodes[:, :n_spots] = np.vstack([item.depth for item in chunk]).astype(np.float64, copy=False)

    left_child = tree.left_child
    right_child = tree.right_child
    for node in range(n_spots, node_count):
        left = int(left_child[node])
        right = int(right_child[node])
        alt_nodes[:, node] = alt_nodes[:, left] + alt_nodes[:, right]
        depth_nodes[:, node] = depth_nodes[:, left] + depth_nodes[:, right]
    total_alt = alt_nodes[:, tree.root].copy()
    total_depth = depth_nodes[:, tree.root].copy()
    total_wt = np.maximum(total_depth - total_alt, 0.0)
    valid_variant = (total_alt > 0.0) & (total_wt > 0.0) & (total_depth > 0.0)
    if not bool(np.any(valid_variant)):
        return
    in_alt = alt_nodes[:, branch_nodes]
    in_depth = depth_nodes[:, branch_nodes]
    out_alt = total_alt[:, None] - in_alt
    out_depth = total_depth[:, None] - in_depth
    p_in = (in_alt + 0.5) / (in_depth + 1.0)
    p_out = (out_alt + 0.5) / (out_depth + 1.0)
    p_all = (total_alt + 0.5) / (total_depth + 1.0)
    ll1 = binom_ll(in_alt, in_depth, p_in) + binom_ll(out_alt, out_depth, p_out)
    ll0 = binom_ll(total_alt, total_depth, p_all)
    valid_branch = (in_depth > 0.0) & (out_depth > 0.0) & (p_in > p_out) & valid_variant[:, None]
    if not bool(np.any(valid_branch)):
        return
    scores = np.where(valid_branch, ll1, -np.inf)
    has_valid = np.any(valid_branch, axis=1)
    valid_rows = np.flatnonzero(has_valid)
    row_scores = scores[valid_rows]
    best_idx = np.argmax(row_scores, axis=1).astype(np.int32, copy=False)
    best_score = row_scores[np.arange(row_scores.shape[0]), best_idx]
    llr = np.maximum(best_score - ll0[valid_rows], 0.0)
    penalty = 0.5 * np.log(total_depth[valid_rows] + 1.0)

    best_nodes = branch_nodes[best_idx]
    best_sizes = branch_sizes[best_idx]
    best_p_in = p_in[valid_rows, best_idx]
    best_p_out = p_out[valid_rows, best_idx]
    for out_i, row_i in enumerate(valid_rows.tolist()):
        variant = chunk[int(row_i)]
        variant.best_node = int(best_nodes[out_i])
        variant.best_branch_size = int(best_sizes[out_i])
        variant.llr = float(llr[out_i])
        variant.penalty = float(penalty[out_i])
        variant.p_in = float(best_p_in[out_i])
        variant.p_out = float(best_p_out[out_i])


def score_binary_variant_chunk_against_tree(
    chunk: list[Variant],
    tree: TreeState,
    *,
    n_spots: int,
    branch_nodes: np.ndarray,
    branch_sizes: np.ndarray,
    genome_detection_alt_prob: float,
) -> None:
    if not chunk:
        return
    for variant in chunk:
        reset_variant_score(variant)
    n_variants = len(chunk)
    node_count = int(tree.node_sizes.size)
    hit_nodes = np.zeros((n_variants, node_count), dtype=np.float64)
    power_nodes = np.zeros((n_variants, node_count), dtype=np.float64)
    neg_power_nodes = np.zeros((n_variants, node_count), dtype=np.float64)
    for idx, item in enumerate(chunk):
        _, present, power = autosomal_presence_power(
            item.alt, item.depth, genome_detection_alt_prob=genome_detection_alt_prob,
        )
        hit_nodes[idx, :n_spots] = np.where(present, power, 0.0)
        power_nodes[idx, :n_spots] = power
        neg_power_nodes[idx, :n_spots] = np.where(present, 0.0, power)
    left_child = tree.left_child
    right_child = tree.right_child
    for node in range(n_spots, node_count):
        left = int(left_child[node])
        right = int(right_child[node])
        hit_nodes[:, node] = hit_nodes[:, left] + hit_nodes[:, right]
        power_nodes[:, node] = power_nodes[:, left] + power_nodes[:, right]
        neg_power_nodes[:, node] = neg_power_nodes[:, left] + neg_power_nodes[:, right]
    total_hits = hit_nodes[:, tree.root].copy()
    total_power = power_nodes[:, tree.root].copy()
    total_neg_power = neg_power_nodes[:, tree.root].copy()
    valid_variant = (total_hits > 0.0) & (total_power > 0.0) & (total_neg_power > 0.0)
    if not bool(np.any(valid_variant)):
        return
    in_hits = hit_nodes[:, branch_nodes]
    in_power = power_nodes[:, branch_nodes]
    out_hits = total_hits[:, None] - in_hits
    out_power = total_power[:, None] - in_power
    p_in = np.clip((in_hits + 0.5) / (in_power + 1.0), 1e-5, 1.0)
    p_out = np.clip((out_hits + 0.5) / (out_power + 1.0), 1e-5, 1.0)
    p_all = np.clip((total_hits + 0.5) / (total_power + 1.0), 1e-5, 1.0)
    ll1 = poisson_power_ll(in_hits, in_power, p_in) + poisson_power_ll(out_hits, out_power, p_out)
    ll0 = poisson_power_ll(total_hits, total_power, p_all)
    valid_branch = (
        (in_power > 0.0)
        & (out_power > 0.0)
        & (in_hits > 0.0)
        & (p_in > p_out)
        & valid_variant[:, None]
    )
    if not bool(np.any(valid_branch)):
        return
    scores = np.where(valid_branch, ll1, -np.inf)
    has_valid = np.any(valid_branch, axis=1)
    valid_rows = np.flatnonzero(has_valid)
    row_scores = scores[valid_rows]
    best_idx = np.argmax(row_scores, axis=1).astype(np.int32, copy=False)
    best_score = row_scores[np.arange(row_scores.shape[0]), best_idx]
    llr = np.maximum(best_score - ll0[valid_rows], 0.0)
    penalty = 0.5 * np.log(total_power[valid_rows] + 1.0)

    best_nodes = branch_nodes[best_idx]
    best_sizes = branch_sizes[best_idx]
    best_p_in = p_in[valid_rows, best_idx]
    best_p_out = p_out[valid_rows, best_idx]
    for out_i, row_i in enumerate(valid_rows.tolist()):
        variant = chunk[int(row_i)]
        variant.best_node = int(best_nodes[out_i])
        variant.best_branch_size = int(best_sizes[out_i])
        variant.llr = float(llr[out_i])
        variant.penalty = float(penalty[out_i])
        variant.p_in = float(best_p_in[out_i])
        variant.p_out = float(best_p_out[out_i])


def score_variant_chunk_against_tree(
    chunk: list[Variant],
    tree: TreeState,
    *,
    n_spots: int,
    branch_nodes: np.ndarray,
    branch_sizes: np.ndarray,
    genome_detection_alt_prob: float,
) -> None:
    mt_chunk = [item for item in chunk if is_mt_variant(item)]
    binary_chunk = [item for item in chunk if not is_mt_variant(item)]
    if mt_chunk:
        score_vaf_variant_chunk_against_tree(
            mt_chunk,
            tree,
            n_spots=int(n_spots),
            branch_nodes=branch_nodes,
            branch_sizes=branch_sizes,
        )
    if binary_chunk:
        score_binary_variant_chunk_against_tree(
            binary_chunk,
            tree,
            n_spots=int(n_spots),
            branch_nodes=branch_nodes,
            branch_sizes=branch_sizes,
            genome_detection_alt_prob=float(genome_detection_alt_prob),
        )


def score_variants_against_tree(
    variants: list[Variant],
    tree: TreeState,
    n_spots: int,
    *,
    min_branch_spots: int,
    min_branch_frac: float,
    genome_detection_alt_prob: float,
    jobs: int = 1,
) -> None:
    all_nodes = np.arange(int(tree.node_sizes.size), dtype=np.int32)
    min_size = max(
        1,
        int(min_branch_spots),
        max(3, min(15, int(math.ceil(float(min_branch_frac) * float(n_spots))))),
    )
    branch_keep = (
        (all_nodes != int(tree.root))
        & (tree.node_sizes >= min_size)
        & (tree.node_sizes < int(n_spots))
    )
    branch_nodes = all_nodes[branch_keep]
    branch_sizes = tree.node_sizes[branch_nodes].astype(np.int32, copy=False)

    worker_count = min(max(1, int(jobs)), max(len(variants), 1))
    branch_count = max(int(branch_nodes.size), 1)
    node_count = max(int(tree.node_sizes.size), 1)
    bytes_per_variant = 8 * (2 * node_count + 8 * branch_count)
    worker_budget = max(32 * 1024 * 1024, min(128 * 1024 * 1024, (512 * 1024 * 1024) // worker_count))
    chunk_size = max(1, min(len(variants), int(worker_budget // max(bytes_per_variant, 1))))
    chunks = [variants[start : start + chunk_size] for start in range(0, len(variants), chunk_size)]

    def score_chunk(chunk: list[Variant]) -> None:
        score_variant_chunk_against_tree(
            chunk,
            tree,
            n_spots=int(n_spots),
            branch_nodes=branch_nodes,
            branch_sizes=branch_sizes,
            genome_detection_alt_prob=float(genome_detection_alt_prob),
        )
    if worker_count <= 1 or len(chunks) <= 1:
        for chunk in chunks:
            score_chunk(chunk)
        return
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(score_chunk, chunk) for chunk in chunks]
        for future in futures:
            future.result()


def genomic_locus_weights(
    variants: list[Variant],
    *,
    window_bp: int,
    normalization_power: float,
    minimum_locus_size: int,
) -> np.ndarray:
    """Cap each qualifying connected locus at minimum_locus_size - 1 votes."""
    weights = np.ones((len(variants),), dtype=np.float32)
    window = max(0, int(window_bp))
    power = float(normalization_power)
    minimum_size = max(2, int(minimum_locus_size))
    if window <= 0 or power <= 0.0 or len(variants) < minimum_size:
        return weights
    by_chromosome: dict[str, list[tuple[int, int]]] = {}
    for variant_idx, variant in enumerate(variants):
        fields = str(variant.variant).split(":", 2)
        if len(fields) < 2:
            continue
        try:
            position = int(fields[1])
        except ValueError:
            continue
        by_chromosome.setdefault(fields[0], []).append((position, variant_idx))
    for entries in by_chromosome.values():
        entries.sort()
        cluster: list[tuple[int, int]] = []
        previous_position: int | None = None
        for entry in entries:
            position = int(entry[0])
            if previous_position is None or position - previous_position <= window:
                cluster.append(entry)
            else:
                if len(cluster) >= minimum_size:
                    cluster_weight = np.float32(
                        ((minimum_size - 1.0) / float(len(cluster))) ** power
                    )
                    for _, variant_idx in cluster:
                        weights[variant_idx] = cluster_weight
                cluster = [entry]
            previous_position = position
        if len(cluster) >= minimum_size:
            cluster_weight = np.float32(
                ((minimum_size - 1.0) / float(len(cluster))) ** power
            )
            for _, variant_idx in cluster:
                weights[variant_idx] = cluster_weight
    return weights


def prepare_complex_diffusion_state(
    admitted: list[Variant],
    *,
    embedding: np.ndarray,
    neighbor_k: int,
    diffusion_strength: float,
    diffusion_steps: int,
    diffusion_sigma_multiplier: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    emb = np.asarray(embedding, dtype=np.float32)
    n_spots = int(emb.shape[0])
    neighbor_weights, neighbor_idx = build_embedding_neighbor_graph(
        embedding=emb,
        neighbor_k=int(neighbor_k),
        sigma_multiplier=float(diffusion_sigma_multiplier),
    )
    q_raw = np.full((len(admitted), n_spots), 0.5, dtype=np.float32)
    evidence_raw = np.zeros((len(admitted), n_spots), dtype=np.float32)
    for variant_idx, variant in enumerate(admitted):
        depth = np.maximum(np.asarray(variant.depth, dtype=np.float64), 0.0)
        observed = depth > 0.0
        if not bool(np.any(observed)):
            continue
        if is_mt_variant(variant):
            alt = np.maximum(np.asarray(variant.alt, dtype=np.float64), 0.0)
            q_raw[variant_idx, observed] = (
                (alt[observed] + 0.5) / (depth[observed] + 1.0)
            ).astype(np.float32)
            evidence_raw[variant_idx, observed] = np.clip(
                depth[observed] / (depth[observed] + 10.0),
                0.0,
                1.0,
            ).astype(np.float32)
        else:
            _, present, power = autosomal_presence_power(variant.alt, depth)
            power_arr = np.asarray(power, dtype=np.float32)
            informative = power_arr > 0.0
            q_raw[variant_idx, informative] = present[informative].astype(np.float32, copy=False)
            evidence_raw[variant_idx] = power_arr
    q, evidence = diffuse_evidence_state(
        q_raw=q_raw,
        evidence_raw=evidence_raw,
        neighbor_weights=neighbor_weights,
        neighbor_idx=neighbor_idx,
        diffusion_strength=float(diffusion_strength),
        diffusion_steps=int(diffusion_steps),
    )
    return q, evidence, neighbor_idx


def evidence_weighted_jaccard_tree_distance(
    variants: list[Variant],
    *,
    embedding: np.ndarray,
    neighbor_k: int = TREE_NEIGHBOR_K,
    diffusion_strength: float = TREE_DIFFUSION_STRENGTH,
    diffusion_steps: int = TREE_DIFFUSION_STEPS,
    diffusion_sigma_multiplier: float = TREE_DIFFUSION_SIGMA_MULTIPLIER,
    variant_locus_window_bp: int = defaults.PREDICT_TREE_VARIANT_LOCUS_WINDOW_BP,
    variant_locus_normalization_power: float = defaults.PREDICT_TREE_VARIANT_LOCUS_NORMALIZATION_POWER,
    variant_locus_min_size: int = defaults.PREDICT_TREE_VARIANT_LOCUS_MIN_SIZE,
) -> np.ndarray:
    """Uniform-prior generalized Jaccard with harmonic pair evidence.

    Pair-specific evidence makes this a dissimilarity, without a triangle-inequality
    guarantee. Embedding affects diffusion only; positive distances are median-scaled.
    """
    admitted = [item for item in variants if item.tree_admitted]
    if not admitted:
        raise RuntimeError("No tree-admitted variants are available for evidence_weighted_jaccard.")
    q, evidence, _ = prepare_complex_diffusion_state(
        admitted, embedding=embedding, neighbor_k=neighbor_k,
        diffusion_strength=diffusion_strength, diffusion_steps=diffusion_steps,
        diffusion_sigma_multiplier=diffusion_sigma_multiplier,
    )
    loci = genomic_locus_weights(
        admitted, window_bp=variant_locus_window_bp,
        normalization_power=variant_locus_normalization_power,
        minimum_locus_size=variant_locus_min_size,
    )
    n = q.shape[1]
    numerator = np.zeros((n, n), dtype=np.float32)
    denominator = np.zeros_like(numerator)
    for signal, support, locus in zip(q, evidence, loci):
        pair_weight = 2 * support[:, None] * support[None, :] / np.maximum(
            support[:, None] + support[None, :], 1e-12
        )
        pair_weight *= np.float32(locus)
        numerator += pair_weight * np.abs(signal[:, None] - signal[None, :])
        denominator += pair_weight * np.maximum(signal[:, None], signal[None, :])
    distance = np.ones((n, n), dtype=np.float64)
    observed = denominator > 1e-8
    distance[observed] = numerator[observed] / denominator[observed]
    positive = distance[distance > 0]
    distance /= np.median(positive) if positive.size else 1.0
    np.fill_diagonal(distance, 0.0)
    return distance


def complex_diffusion_tree_distance(
    variants: list[Variant],
    *,
    embedding: np.ndarray,
    neighbor_k: int = TREE_NEIGHBOR_K,
    diffusion_strength: float = TREE_DIFFUSION_STRENGTH,
    diffusion_steps: int = TREE_DIFFUSION_STEPS,
    diffusion_sigma_multiplier: float = TREE_DIFFUSION_SIGMA_MULTIPLIER,
    spatial_pairwise_evidence_active: bool = False,
    rank_prior_active: bool = False,
    spatial_hierarchy_active: bool = False,
    variant_locus_window_bp: int = defaults.PREDICT_TREE_VARIANT_LOCUS_WINDOW_BP,
    variant_locus_normalization_power: float = defaults.PREDICT_TREE_VARIANT_LOCUS_NORMALIZATION_POWER,
    variant_locus_min_size: int = defaults.PREDICT_TREE_VARIANT_LOCUS_MIN_SIZE,
) -> np.ndarray:
    admitted = [item for item in variants if item.tree_admitted]
    if not admitted:
        raise RuntimeError("No tree-admitted variants are available for complex_diffusion tree building.")
    n_spots = int(np.asarray(embedding).shape[0])
    q, evidence, _ = prepare_complex_diffusion_state(
        admitted,
        embedding=embedding,
        neighbor_k=int(neighbor_k),
        diffusion_strength=float(diffusion_strength),
        diffusion_steps=int(diffusion_steps),
        diffusion_sigma_multiplier=float(diffusion_sigma_multiplier),
    )
    locus_weights = genomic_locus_weights(
        admitted,
        window_bp=int(variant_locus_window_bp),
        normalization_power=float(variant_locus_normalization_power),
        minimum_locus_size=int(variant_locus_min_size),
    )

    numerator = np.zeros((n_spots, n_spots), dtype=np.float32)
    pair_evidence = (
        np.zeros((n_spots, n_spots), dtype=np.float32)
        if spatial_pairwise_evidence_active
        else None
    )
    used_variant_weight = 0.0
    positive_rank_priors = np.asarray(
        [active_variant_weight(variant) for variant in admitted],
        dtype=np.float64,
    )
    positive_rank_priors = positive_rank_priors[
        np.isfinite(positive_rank_priors) & (positive_rank_priors > 0.0)
    ]
    median_rank_prior = (
        float(np.median(positive_rank_priors)) if positive_rank_priors.size else 1.0
    )
    rank_prior_cap = math.inf
    if positive_rank_priors.size:
        prior_q1, prior_q3 = np.quantile(positive_rank_priors, [0.25, 0.75])
        prior_upper_fence = prior_q3 + (
            SPATIAL_PAIRWISE_RANK_PRIOR_IQR_MULTIPLIER * (prior_q3 - prior_q1)
        )
        if float(np.max(positive_rank_priors)) > float(prior_upper_fence):
            rank_prior_cap = SPATIAL_PAIRWISE_RANK_PRIOR_CAP_MEDIAN_MULTIPLIER
    if rank_prior_active or spatial_hierarchy_active:
        rank_prior_cap = SPATIAL_PAIRWISE_RANK_PRIOR_CAP_MEDIAN_MULTIPLIER
    for variant_idx in range(q.shape[0]):
        power = evidence[variant_idx].astype(np.float32, copy=False)
        if float(np.max(power, initial=0.0)) <= 0.0:
            continue
        if pair_evidence is None:
            pair_power = np.minimum(power[:, None], power[None, :]).astype(
                np.float32, copy=False
            )
        else:
            left = power[:, None]
            right = power[None, :]
            pair_power = (
                2.0 * left * right / np.maximum(left + right, np.float32(1e-12))
            ).astype(np.float32, copy=False)
        if float(np.max(pair_power, initial=0.0)) <= 0.0:
            continue
        np.fill_diagonal(pair_power, 0.0)
        signal = q[variant_idx].astype(np.float32, copy=False)
        diff = signal[:, None] - signal[None, :]
        locus_weight = float(locus_weights[variant_idx])
        distance_weight = locus_weight
        if pair_evidence is not None or rank_prior_active:
            rank_prior = active_variant_weight(admitted[variant_idx])
            rank_prior_factor = max(float(rank_prior), 0.0) / max(
                median_rank_prior, 1e-12
            )
            rank_prior_factor = min(rank_prior_cap, rank_prior_factor)
            distance_weight *= rank_prior_factor
        numerator += np.float32(distance_weight) * pair_power * (diff * diff)
        if pair_evidence is not None:
            pair_evidence += np.float32(distance_weight) * pair_power
        used_variant_weight += distance_weight
    if used_variant_weight <= 0.0:
        raise RuntimeError("No tree-admitted variants with positive diffused pair power are available.")
    if pair_evidence is None:
        distance = np.sqrt(
            np.clip(numerator / np.float32(used_variant_weight), 0.0, None),
            dtype=np.float32,
        ).astype(np.float64)
    else:
        # No comparable evidence -> maximally uncertain; q is in [0,1], so 1 is the max RMS difference.
        distance = np.ones((n_spots, n_spots), dtype=np.float32)
        comparable = pair_evidence > np.float32(1e-8)
        distance[comparable] = np.sqrt(
            np.clip(
                numerator[comparable] / pair_evidence[comparable],
                0.0,
                None,
            ),
            dtype=np.float32,
        )
        distance = distance.astype(np.float64)
        if spatial_hierarchy_active:
            # Use the same column-standardized Euclidean geometry as diffusion
            # neighbors, without an intermediate hierarchy transformation.
            embedding_condensed = pdist(
                zscore_columns(np.asarray(embedding, dtype=np.float32)),
                metric="euclidean",
            )
            spatial_hierarchy = squareform(
                embedding_condensed,
                checks=False,
            ).astype(np.float64, copy=False)
            mutation_positive = distance[np.isfinite(distance) & (distance > 0.0)]
            spatial_positive = spatial_hierarchy[
                np.isfinite(spatial_hierarchy) & (spatial_hierarchy > 0.0)
            ]
            mutation_scale = (
                float(np.median(mutation_positive)) if mutation_positive.size else 1.0
            )
            spatial_scale = (
                float(np.median(spatial_positive)) if spatial_positive.size else 1.0
            )
            mutation_scaled = distance / max(mutation_scale, 1e-12)
            spatial_scaled = spatial_hierarchy / max(spatial_scale, 1e-12)
            distance = np.sqrt(
                (1.0 - SPATIAL_HIERARCHY_SHARE) * mutation_scaled * mutation_scaled
                + SPATIAL_HIERARCHY_SHARE * spatial_scaled * spatial_scaled
            )
    np.fill_diagonal(distance, 0.0)
    return distance


def zscore_columns(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("zscore_columns expects a 2D matrix.")
    if arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float32)
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return ((arr - mu) / sd).astype(np.float32)


def build_embedding_neighbor_graph(
    *,
    embedding: np.ndarray,
    neighbor_k: int,
    sigma_multiplier: float = TREE_DIFFUSION_SIGMA_MULTIPLIER,
) -> tuple[np.ndarray, np.ndarray]:
    emb = zscore_columns(np.asarray(embedding, dtype=np.float32))
    if emb.ndim != 2 or emb.shape[0] < 2:
        raise ValueError("Embedding diffusion requires at least two spots.")
    if emb.shape[1] == 0:
        raise ValueError("Embedding diffusion requires at least one feature column.")
    n_spots = int(emb.shape[0])
    k = max(1, min(int(neighbor_k), n_spots - 1))
    dist = squareform(pdist(emb, metric="euclidean")).astype(np.float32)
    finite = dist[np.isfinite(dist) & (dist > 0.0)]
    if finite.size == 0:
        raise ValueError("Embedding diffusion requires non-zero embedding distances.")
    np.fill_diagonal(dist, np.inf)
    neighbor_idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    neighbor_dist = np.take_along_axis(dist, neighbor_idx, axis=1)
    sigma_scale = float(sigma_multiplier)
    if not np.isfinite(sigma_scale) or sigma_scale <= 0.0:
        raise ValueError("Embedding diffusion Gaussian sigma multiplier must be positive.")
    sigma = float(np.median(finite)) * sigma_scale
    if not np.isfinite(sigma) or sigma <= 0.0:
        sigma = 1.0
    weights = np.exp(-(neighbor_dist ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    weights = (weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-8, None)).astype(np.float32)
    return weights, neighbor_idx.astype(np.int32)


def diffuse_evidence_state(
    q_raw: np.ndarray,
    evidence_raw: np.ndarray,
    *,
    neighbor_weights: np.ndarray,
    neighbor_idx: np.ndarray,
    diffusion_strength: float,
    diffusion_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    rho = float(diffusion_strength)
    steps = max(0, int(diffusion_steps))
    if steps <= 0 or rho <= 0.0:
        return q_raw.copy(), evidence_raw.copy()
    signal = evidence_raw * (2.0 * q_raw - 1.0)
    support = evidence_raw.copy()
    for _ in range(steps):
        gathered_signal = np.zeros_like(signal)
        gathered_support = np.zeros_like(support)
        for i in range(neighbor_idx.shape[0]):
            idx = neighbor_idx[i]
            w = neighbor_weights[i]
            gathered_signal[:, i] = signal[:, idx] @ w
            gathered_support[:, i] = support[:, idx] @ w
        signal = (1.0 - rho) * signal + rho * gathered_signal
        support = (1.0 - rho) * support + rho * gathered_support
    q = 0.5 * (1.0 + signal / np.clip(support, 1e-8, None))
    q = np.clip(q, 0.0, 1.0).astype(np.float32)
    q = np.where(support > 1e-6, q, 0.5).astype(np.float32)
    support = np.clip(support, 0.0, 1.0).astype(np.float32)
    return q, support


def build_predict_tree(
    variants: list[Variant],
    *,
    tree_method: str,
    tree_linkage_method: str,
    tree_spatial_pairwise_evidence_active: bool,
    tree_rank_prior_active: bool,
    tree_spatial_hierarchy_active: bool,
    tree_embedding_neighbor_k: int,
    tree_embedding_diffusion_strength: float,
    tree_embedding_diffusion_steps: int,
    tree_embedding_diffusion_sigma_multiplier: float,
    tree_variant_locus_window_bp: int,
    tree_variant_locus_normalization_power: float,
    tree_variant_locus_min_size: int,
    embedding: np.ndarray,
) -> tuple[TreeState, str, str]:
    method = str(tree_method).strip().lower()
    if method == "evidence_weighted_jaccard":
        distance = evidence_weighted_jaccard_tree_distance(
            variants,
            embedding=embedding,
            neighbor_k=int(tree_embedding_neighbor_k),
            diffusion_strength=float(tree_embedding_diffusion_strength),
            diffusion_steps=int(tree_embedding_diffusion_steps),
            diffusion_sigma_multiplier=float(tree_embedding_diffusion_sigma_multiplier),
            variant_locus_window_bp=int(tree_variant_locus_window_bp),
            variant_locus_normalization_power=float(tree_variant_locus_normalization_power),
            variant_locus_min_size=int(tree_variant_locus_min_size),
        )
        distance_label = "evidence_weighted_generalized_jaccard_uniform_prior_median_scaled"
    elif method == "complex_diffusion":
        distance = complex_diffusion_tree_distance(
            variants,
            embedding=embedding,
            neighbor_k=int(tree_embedding_neighbor_k),
            diffusion_strength=float(tree_embedding_diffusion_strength),
            diffusion_steps=int(tree_embedding_diffusion_steps),
            diffusion_sigma_multiplier=float(tree_embedding_diffusion_sigma_multiplier),
            spatial_pairwise_evidence_active=bool(tree_spatial_pairwise_evidence_active),
            rank_prior_active=bool(tree_rank_prior_active),
            spatial_hierarchy_active=bool(tree_spatial_hierarchy_active),
            variant_locus_window_bp=int(tree_variant_locus_window_bp),
            variant_locus_normalization_power=float(tree_variant_locus_normalization_power),
            variant_locus_min_size=int(tree_variant_locus_min_size),
        )
        distance_label = "pair_power_presence_vaf_embedding_diffusion"
        if tree_spatial_pairwise_evidence_active:
            distance_label += "_spatial_pairwise_evidence_normalized"
            if tree_spatial_hierarchy_active:
                distance_label += "_embedding_standardized_euclidean_0.2pct"
        if tree_rank_prior_active:
            distance_label += "_candidate_rank_prior_cap3"
    else:
        raise ValueError(f"unsupported tree_method: {tree_method}")
    return (
        tree_from_distance(distance, linkage_method=tree_linkage_method),
        distance_label,
        "embedding_diffusion",
    )


def tree_admission_pass(
    variant: Variant,
    *,
    n_spots: int,
    min_branch_frac: float,
    min_llr_margin: float,
    min_p_in: float,
    min_delta: float,
    min_ratio: float,
    max_p_out: float,
    allow_admitted: bool = False,
) -> tuple[bool, str, float]:
    if variant.tree_admitted and not bool(allow_admitted):
        return False, "already_admitted", 0.0
    min_branch = max(3, min(15, int(math.ceil(float(min_branch_frac) * float(n_spots)))))
    if int(variant.best_branch_size) < min_branch:
        return False, "branch_too_small", 0.0
    margin = float(variant.llr) - float(variant.penalty)
    if margin < float(min_llr_margin):
        return False, "low_llr_margin", margin
    if float(variant.p_in) < float(min_p_in):
        return False, "low_p_in", margin
    if float(variant.p_out) > float(max_p_out):
        return False, "high_p_out", margin
    delta = float(variant.p_in) - float(variant.p_out)
    ratio = (float(variant.p_in) + 1e-4) / (float(variant.p_out) + 1e-4)
    if delta < float(min_delta) and ratio < float(min_ratio):
        return False, "low_vaf_contrast", margin
    return True, "admitted", margin


def candidate_margin_cutoffs(
    candidates: list[tuple[float, float, float, float, Variant]],
    *,
    mode: str,
    fixed_margin: float,
) -> tuple[float, float]:
    rows = [row for row in candidates if np.isfinite(float(row[0]))]
    if str(mode) == "fixed":
        value = float(fixed_margin)
        return value, value
    if not rows:
        value = float(fixed_margin)
        return value, value
    if str(mode) == "candidate_mt_q95_auto_global_q95":
        mt_values = np.asarray([float(row[0]) for row in rows if is_mt_variant(row[4])], dtype=np.float64)
        auto_values = np.asarray([float(row[0]) for row in rows if not is_mt_variant(row[4])], dtype=np.float64)
        mt_cutoff = float(np.quantile(mt_values, 0.95)) if mt_values.size else float(fixed_margin)
        auto_cutoff = float(np.quantile(auto_values, 0.95)) if auto_values.size else float(fixed_margin)
        return mt_cutoff, auto_cutoff
    raise ValueError(f"unsupported tree admission margin reference: {mode}")


def candidate_rank_key(candidate: tuple[float, float, float, float, Variant]) -> tuple[float, float, float, float]:
    return (float(candidate[0]), float(candidate[1]), float(candidate[2]), float(candidate[3]))


def write_trace_admission_row(
    writer: csv.writer,
    *,
    iteration: int,
    admitted_count: int,
    candidate_count: int,
    admitted: Variant,
) -> None:
    writer.writerow(
        [
            iteration,
            admitted_count,
            candidate_count,
            admitted.variant_id,
            admitted.variant,
            admitted.list_source,
            f"{float(admitted.llr - admitted.penalty):.12g}",
            f"{float(admitted.llr):.12g}",
            f"{float(admitted.p_in - admitted.p_out):.12g}",
            admitted.best_branch_size,
            f"{float(admitted.p_in):.12g}",
            f"{float(admitted.p_out):.12g}",
        ]
    )


def newick_from_tree(tree: TreeState, labels: list[str]) -> str:
    n = len(labels)
    old_recursion_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_recursion_limit, int(n) * 4 + 100))
    heights = {idx: 0.0 for idx in range(n)}
    for row_idx, row in enumerate(tree.linkage_matrix):
        heights[n + row_idx] = max(float(row[2]) / 2.0, 0.0)
    def quote(label: str) -> str:
        text = str(label).replace("'", "''")
        return f"'{text}'"
    def rec(node: int, parent_height: float | None = None) -> str:
        height = float(heights.get(node, 0.0))
        length = 0.0 if parent_height is None else max(float(parent_height) - height, 0.0)
        if node < n:
            return f"{quote(labels[node])}:{length:.8g}"
        left, right = tree.children[node]
        return f"({rec(left, height)},{rec(right, height)}):{length:.8g}"
    try:
        return rec(tree.root, None) + ";"
    finally:
        sys.setrecursionlimit(old_recursion_limit)


def write_weight_table(path: Path, variants: list[Variant], selected: set[str]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "variant_id",
                "variant",
                "list_source",
                "weight",
                "selected_995",
                "best_node",
                "best_branch_size",
                "llr",
                "penalty",
                "llr_margin",
                "p_in",
                "p_out",
                "sum_alt",
                "sum_wt",
                "covered_positions",
                "tree_admitted",
                "tree_admission_round",
                "tree_admission_reason",
            ]
        )
        for item in sorted(variants, key=lambda x: (int(x.tree_admitted), x.weight), reverse=True):
            llr_margin = float(item.llr) - float(item.penalty)
            writer.writerow(
                [
                    item.variant_id,
                    item.variant,
                    item.list_source,
                    f"{item.weight:.12g}",
                    int(item.variant_id in selected),
                    item.best_node,
                    item.best_branch_size,
                    f"{item.llr:.12g}",
                    f"{item.penalty:.12g}",
                    f"{llr_margin:.12g}",
                    f"{item.p_in:.12g}",
                    f"{item.p_out:.12g}",
                    f"{float(item.alt.sum()):.12g}",
                    f"{float(np.maximum(item.depth - item.alt, 0.0).sum()):.12g}",
                    int(np.sum(item.depth > 0.0)),
                    int(bool(item.tree_admitted)),
                    int(item.tree_admission_round),
                    item.tree_admission_reason,
                ]
            )


def sorted_tree_variants(variants: list[Variant]) -> list[Variant]:
    admitted = [item for item in variants if item.tree_admitted]
    return sorted(
        admitted,
        key=lambda item: (
            0 if item.list_source == "initial" else 1,
            int(item.tree_admission_round),
            -float(item.llr - item.penalty),
            item.variant,
            item.variant_id,
        ),
    )


def write_tree_variant_lists(tsv_path: Path, txt_path: Path, variants: list[Variant]) -> int:
    admitted = sorted_tree_variants(variants)
    with open(tsv_path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "rank",
                "variant_id",
                "variant",
                "list_source",
                "tree_admission_round",
                "tree_admission_reason",
                "best_node",
                "best_branch_size",
                "llr",
                "penalty",
                "llr_margin",
                "p_in",
                "p_out",
                "sum_alt",
                "sum_wt",
                "covered_positions",
            ]
        )
        for rank, item in enumerate(admitted, start=1):
            llr_margin = float(item.llr) - float(item.penalty)
            writer.writerow(
                [
                    rank,
                    item.variant_id,
                    item.variant,
                    item.list_source,
                    int(item.tree_admission_round),
                    item.tree_admission_reason,
                    item.best_node,
                    item.best_branch_size,
                    f"{item.llr:.12g}",
                    f"{item.penalty:.12g}",
                    f"{llr_margin:.12g}",
                    f"{item.p_in:.12g}",
                    f"{item.p_out:.12g}",
                    f"{float(item.alt.sum()):.12g}",
                    f"{float(np.maximum(item.depth - item.alt, 0.0).sum()):.12g}",
                    int(np.sum(item.depth > 0.0)),
                ]
            )
    with open(txt_path, "w", encoding="utf-8") as handle:
        for item in admitted:
            handle.write(f"{item.variant}\n")
    return len(admitted)


def prepare_build_candidates(encode_dir: Path, output_dir: Path, sample_id: str,
            spatial_top_n: int, vafrank_top_n: int) -> dict:
    from types import SimpleNamespace
    import run_train_phyloembed_iterations as train

    if encode_dir.resolve() == output_dir.resolve() or encode_dir.resolve() in output_dir.resolve().parents:
        raise SystemExit("Build inputs must be written outside the encode directory.")
    if spatial_top_n < 0 or vafrank_top_n < 0:
        raise SystemExit("Initial top N values must be nonnegative.")
    summary = json.loads((encode_dir/f'{sample_id}_train_iteration_summary.json').read_text())
    missing_ranks = summary['spatial_rank_missing_values']
    spatial = missing_ranks.get('spatial') is not None
    with (encode_dir/f'{sample_id}_train_variant_weights.tsv').open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    candidates = []
    for row in rows:
        if row['training_eligible'] != '1':
            continue
        item = SimpleNamespace(**row)
        item.metric_rank = int(item.metric_rank)
        item.training_eligible = True
        for name in ['spatial_rank', 'vafrank_rank']:
            rank = train.parse_float(row.get(name))
            setattr(item, name, int(rank) if math.isfinite(rank) else None)
        candidates.append(item)
    header = None
    pool = {}
    for kind in ['somatic', 'candidate']:
        path = encode_dir/f'{sample_id}_train_{kind}.mat.gz'
        with train.open_text(path) as handle:
            current = next(handle)
            if header is not None and current != header:
                raise SystemExit("Encode initial/candidate matrix headers differ.")
            header = current
            for line in handle:
                key = line.split('\t', 1)[0]
                if key in pool:
                    raise SystemExit(f"Duplicate encode candidate ID: {key}")
                pool[key] = line
    absent = {c.variant_id for c in candidates} - pool.keys()
    if absent:
        raise SystemExit(f"Saved eligible candidates missing matrix rows: {sorted(absent)[:10]}")
    sn, vn = (spatial_top_n if spatial else 0), vafrank_top_n
    if spatial and summary.get('predict_initial_qc_required', summary.get('training_qc_required', False)):
        quality = encode_dir/f'{sample_id}_variant_quality_candidates.tsv'
        allowed = {('mm|' if c.source == 'mm' or c.variant.startswith('mm_') else '')
                   + train.canonical_variant_key(c.variant) for c in candidates}
        with quality.open() as handle:
            quality_rows = list(csv.DictReader(handle, delimiter='\t'))
        available = {}
        for kind in ['spatial', 'vafrank']:
            available[kind] = len({row['variant_id'] for row in quality_rows
                if row['status'].upper() == 'PASS'
                and (('mm|' if row['variant_id'].startswith('mm_') else '')
                     + train.canonical_variant_key(row['variant_id'])) in allowed
                and math.isfinite(train.parse_float(row.get('rank_'+kind)))})
        sn, vn = min(sn, available['spatial']), min(vn, available['vafrank'])
        _, srank, vrank = train.load_quality_ranked_initial_variants(
            quality, spatial_top_n=sn, vafrank_top_n=vn, allowed_variant_keys=allowed)
        # The encoder's legacy top-unique helper assumes positive limits.
        srank, vrank = (srank if sn else []), (vrank if vn else [])
        selected, missing = train.match_initial_variants_by_quality_rank(
            candidates, list(dict.fromkeys(srank + vrank)))
        if missing:
            raise SystemExit(f"Initial ranked variants missing from encode candidates: {missing[:10]}")
        selection_source = 'saved_QC_PASS_ranks'
    elif spatial:
        available = {kind: sum(getattr(c, kind+'_rank') is not None
            and missing_ranks.get(kind) is not None
            and 1 <= getattr(c, kind+'_rank') < missing_ranks[kind] for c in candidates)
            for kind in ['spatial', 'vafrank']}
        sn, vn = min(sn, available['spatial']), min(vn, available['vafrank'])
        selected, s, v = train.select_optional_qc_initial_variants(
            candidates, missing_ranks, spatial_top_n=sn, vafrank_top_n=vn)
        srank, vrank = [c.variant for c in s], [c.variant for c in v]
        selection_source = 'saved_filtered_source_ranks'
    else:
        available = dict(spatial=0, vafrank=len(candidates))
        vn = min(vn, available['vafrank'])
        selected = train.select_vafrank_only_initial_variants(candidates, top_n=vn)
        srank, vrank = [], [c.variant for c in selected]
        selection_source = 'saved_VAF_rank'
    ids = [c.variant_id for c in selected]
    if not ids:
        raise SystemExit("No initial variants selected from saved encode candidates.")
    selected_ids = set(ids)
    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {row['variant_id']: row for row in rows}
    for kind, keys in [('initial', ids), ('candidate', [k for k in pool if k not in selected_ids])]:
        with train.open_write_text(output_dir/f'{sample_id}_build_{kind}.mat.gz') as handle:
            handle.write(header)
            for key in keys:
                handle.write(pool[key])
        with (output_dir/f'{sample_id}_build_{kind}_list.tsv').open('w') as handle:
            writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
            writer.writerow(['build_rank', 'variant_id', 'variant'])
            for rank, key in enumerate(keys, 1):
                writer.writerow([rank, key, by_id[key]['variant']])
    result = dict(sample_id=sample_id, encode_dir=str(encode_dir.resolve()),
        selection_source=selection_source, requested_spatial=spatial_top_n if spatial else 0,
        requested_vaf=vafrank_top_n, actual_spatial=sn, actual_vaf=vn,
        available=available, initial_count=len(ids), candidate_count=len(pool)-len(ids),
        spatial_ranked=srank, vaf_ranked=vrank, variant_ids=ids)
    (output_dir/f'{sample_id}_build_input_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f"[INFO] Build initial selection: spatial={sn}, VAF={vn}, unique={len(ids)}; saved encode unchanged.", flush=True)
    return result


def main() -> int:
    args = parse_args()
    if not np.isfinite(args.genome_detection_alt_prob) or not 0.0 < args.genome_detection_alt_prob < 1.0:
        raise SystemExit("--genome-detection-alt-prob must be between 0 and 1 (exclusive).")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.encode_dir:
        build_input_dir = out_dir / "build_inputs"
        prepare_build_candidates(
            args.encode_dir, build_input_dir, args.sample_id,
            defaults.SPATIAL_INITIAL_TOP_N, defaults.VAFRANK_INITIAL_TOP_N,
        )
        args.somatic_matrix = str(build_input_dir / f"{args.sample_id}_build_initial.mat.gz")
        args.candidate_somatic_matrix = str(build_input_dir / f"{args.sample_id}_build_candidate.mat.gz")
        if args.somatic_weight_tsv is None:
            args.somatic_weight_tsv = str(args.encode_dir / f"{args.sample_id}_train_variant_weights.tsv")
    embedding_spots, embedding = load_embedding(args.embedding_tsv)
    embedding_metadata, embedding_metadata_status = load_embedding_metadata(args.embedding_tsv)
    variants, kept_spots, kept_idx = load_variants(
        args.somatic_matrix,
        embedding_spots,
        candidate_somatic_matrix_path=args.candidate_somatic_matrix,
    )
    variants, solid_variant_audit = apply_solid_variant_overrides(
        variants,
        kept_spots,
        germline_list_path=args.solid_germline_list,
        somatic_list_path=args.solid_somatic_list,
        raw_variation_matrix_path=args.raw_variation_matrix,
    )
    somatic_weight_match_count = apply_variant_base_weights(
        variants,
        load_positive_variant_weights(args.somatic_weight_tsv),
    )
    embedding = embedding[kept_idx]

    tree_method = str(args.tree_method)
    uniform_jaccard = tree_method == "evidence_weighted_jaccard"
    if uniform_jaccard:
        # Keep encode weights unchanged on disk; build gives every admitted variant one vote.
        for item in variants:
            item.base_weight = 1.0
    tree_linkage_requested_method = str(args.tree_linkage_method).strip().lower()
    tree_linkage_method = tree_linkage_requested_method
    tree_spatial_distance_requested_mode = str(args.tree_spatial_distance_mode).strip().lower()
    tree_rank_prior_active = not uniform_jaccard and tree_spatial_distance_requested_mode == "pairwise_evidence"
    tree_spatial_distance_mode = "none"
    tree_pairwise_evidence_active = False
    tree_spatial_hierarchy_active = False
    tree_spatial_distance_modality_gate = embedding_metadata_status
    if uniform_jaccard:
        tree_pairwise_evidence_active = True
        tree_spatial_distance_modality_gate = "direct_embedding_distance_disabled"
    elif tree_spatial_distance_requested_mode == "pairwise_evidence":
        tree_pairwise_evidence_active = True
        modalities = {
            str(value).strip().lower()
            for value in embedding_metadata.get("modalities", [])
        }
        spatial_multimodal = bool(embedding_metadata.get("spatial_features_used", False)) and (
            "spatial" in modalities
        )
        image_multimodal = bool(embedding_metadata.get("pathology_features_used", False)) and (
            "image" in modalities
        )
        tree_spatial_distance_mode = "embedding_euclidean"
        tree_spatial_hierarchy_active = True
        if spatial_multimodal or image_multimodal:
            tree_spatial_distance_modality_gate = "enabled_spatial_multimodal_embedding"
        else:
            tree_spatial_distance_modality_gate = (
                "enabled_expression_only_embedding"
            )
    if tree_linkage_requested_method == "spatial_weighted":
        tree_linkage_method = "weighted" if tree_pairwise_evidence_active else "complete"
    tree_embedding_neighbor_k = max(1, int(args.tree_embedding_neighbor_k))
    tree_embedding_diffusion_strength = finite_nonnegative_float(
        args.tree_embedding_diffusion_strength,
        name="--tree-embedding-diffusion-strength",
    )
    if tree_embedding_diffusion_strength > 1.0:
        raise SystemExit("--tree-embedding-diffusion-strength must be no greater than 1.")
    tree_embedding_diffusion_steps = max(0, int(args.tree_embedding_diffusion_steps))
    tree_embedding_diffusion_sigma_multiplier = finite_nonnegative_float(
        args.tree_embedding_diffusion_sigma_multiplier,
        name="--tree-embedding-diffusion-sigma-multiplier",
    )
    if tree_embedding_diffusion_sigma_multiplier <= 0.0:
        raise SystemExit("--tree-embedding-diffusion-sigma-multiplier must be positive.")
    tree_variant_locus_window_bp = max(0, int(args.tree_variant_locus_window_bp))
    tree_variant_locus_normalization_power = finite_nonnegative_float(
        args.tree_variant_locus_normalization_power,
        name="--tree-variant-locus-normalization-power",
    )
    if tree_variant_locus_normalization_power > 1.0:
        raise SystemExit("--tree-variant-locus-normalization-power must be no greater than 1.")
    tree_variant_locus_min_size = max(2, int(args.tree_variant_locus_min_size))
    trace_path = out_dir / f"{args.sample_id}_predict_em_trace.tsv"
    stop_reason = "no_candidate_passed"
    final_iteration = 0
    frozen_candidate_ids: set[str] | None = None
    admission_policy = str(args.tree_admission_policy)
    max_candidate_admitted = int(args.tree_admission_max_admitted)
    max_candidate_admitted = -1 if max_candidate_admitted == -1 else max(1, max_candidate_admitted)
    if admission_policy == "cumulative" and max_candidate_admitted != -1:
        raise SystemExit("cumulative admission requires --tree-admission-max-admitted -1.")
    max_admission_rounds = max(int(args.tree_admission_max_rounds), 0)
    final_pruning = max_admission_rounds == 0
    final_pruning_rounds = 0
    if final_pruning:
        stop_reason = "max_admission_rounds"
    initial_pool = [item for item in variants if item.list_source == "initial"]
    protected_pool = [
        item for item in variants if item.list_source == "initial" or item.solid_somatic
    ]
    for item in protected_pool:
        item.tree_admitted = True
        item.tree_admission_round = 0
        item.tree_admission_reason = (
            "solid_somatic_override" if item.solid_somatic else "initial"
        )
        item.weight = active_variant_weight(item)
    tree_options = dict(
        tree_method=tree_method,
        tree_linkage_method=tree_linkage_method,
        tree_spatial_pairwise_evidence_active=tree_pairwise_evidence_active,
        tree_rank_prior_active=tree_rank_prior_active,
        tree_spatial_hierarchy_active=tree_spatial_hierarchy_active,
        tree_embedding_neighbor_k=int(tree_embedding_neighbor_k),
        tree_embedding_diffusion_strength=float(tree_embedding_diffusion_strength),
        tree_embedding_diffusion_steps=int(tree_embedding_diffusion_steps),
        tree_embedding_diffusion_sigma_multiplier=float(tree_embedding_diffusion_sigma_multiplier),
        tree_variant_locus_window_bp=int(tree_variant_locus_window_bp),
        tree_variant_locus_normalization_power=float(tree_variant_locus_normalization_power),
        tree_variant_locus_min_size=int(tree_variant_locus_min_size),
        embedding=embedding,
    )

    tree, tree_distance_label, tree_diffusion_source = build_predict_tree(variants, **tree_options)

    with open(trace_path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "round",
                "admitted_count",
                "candidate_count",
                "admitted_variant_id",
                "admitted_variant",
                "admitted_list_source",
                "llr_margin",
                "llr",
                "vaf_delta",
                "best_branch_size",
                "p_in",
                "p_out",
            ]
        )
        while True:
            score_variants_against_tree(
                variants,
                tree,
                embedding.shape[0],
                min_branch_spots=int(args.min_branch_spots),
                min_branch_frac=float(args.tree_admission_min_branch_frac),
                genome_detection_alt_prob=float(args.genome_detection_alt_prob),
                jobs=max(1, int(args.jobs)),
            )
            previous_selected = {
                item.variant_id for item in variants
                if item.list_source != "initial" and not item.solid_somatic and item.tree_admitted
            }
            candidates: list[tuple[float, float, float, float, Variant]] = []
            admission_reasons: dict[str, str] = {}
            for item in variants:
                if item.list_source == "initial" or item.solid_somatic:
                    continue
                ok, reason, margin = tree_admission_pass(
                    item,
                    n_spots=int(embedding.shape[0]),
                    min_branch_frac=float(args.tree_admission_min_branch_frac),
                    min_llr_margin=float(args.tree_admission_min_llr_margin),
                    min_p_in=float(args.tree_admission_min_p_in),
                    min_delta=float(args.tree_admission_min_delta),
                    min_ratio=float(args.tree_admission_min_ratio),
                    max_p_out=float(args.tree_admission_max_p_out),
                    allow_admitted=True,
                )
                admission_reasons[item.variant_id] = reason
                if ok:
                    candidates.append((
                        float(margin), float(item.llr),
                        float(item.p_in) - float(item.p_out), float(item.p_in), item,
                    ))
            # Calibrate against the full candidate pool, including current admissions.
            base_candidate_ids = {row[4].variant_id for row in candidates}
            mt_cutoff, auto_cutoff = candidate_margin_cutoffs(
                candidates,
                mode=str(args.tree_admission_margin_reference),
                fixed_margin=float(args.tree_admission_min_llr_margin),
            )
            candidates = [
                row for row in candidates
                if float(row[0]) >= (float(mt_cutoff) if is_mt_variant(row[4]) else float(auto_cutoff))
            ]
            candidates.sort(key=candidate_rank_key, reverse=True)
            cutoff_candidate_ids = {row[4].variant_id for row in candidates}
            if admission_policy == "cumulative":
                # Admission is permanent, including during final validation.
                selected_ranked_ids = sorted(previous_selected)
                if not final_pruning:
                    selected_ranked_ids.extend(
                        row[4].variant_id for row in candidates
                        if row[4].variant_id not in previous_selected
                    )
            elif final_pruning:
                # Only remove during final validation: each rebuild may invalidate
                # another candidate, so rescore until no further removal is needed.
                selected_ranked_ids = [
                    row[4].variant_id for row in candidates
                    if row[4].variant_id in previous_selected
                ]
            elif admission_policy == "single_best":
                new_candidates = [row for row in candidates if row[4].variant_id not in previous_selected]
                if frozen_candidate_ids is None:
                    frozen_candidate_ids = {row[4].variant_id for row in new_candidates}
                new_candidates = [row for row in new_candidates if row[4].variant_id in frozen_candidate_ids]
                selected_ranked_ids = sorted(previous_selected)
                if new_candidates:
                    selected_ranked_ids.append(new_candidates[0][4].variant_id)
            else:
                selected_ranked_ids = [row[4].variant_id for row in candidates]
                if max_candidate_admitted != -1:
                    selected_ranked_ids = selected_ranked_ids[:max_candidate_admitted]
            selected_ids = set(selected_ranked_ids)
            for item in variants:
                if item.list_source == "initial" or item.solid_somatic:
                    continue
                if item.variant_id in selected_ids:
                    if not item.tree_admitted:
                        item.tree_admission_round = final_iteration + 1
                    item.tree_admitted = True
                    item.tree_admission_reason = "admitted_by_tree_fit"
                    if admission_policy == "cumulative" and item.variant_id not in cutoff_candidate_ids:
                        item.tree_admission_reason = "retained_by_cumulative_admission"
                    item.weight = active_variant_weight(item)
                else:
                    if item.variant_id in cutoff_candidate_ids:
                        item.tree_admission_reason = (
                            "not_admitted_during_final_validation" if final_pruning
                            else "outside_topk_admission_cap" if admission_policy == "all_passing_topk"
                            else "not_selected_by_single_best"
                        )
                    elif item.variant_id in base_candidate_ids:
                        item.tree_admission_reason = "below_adaptive_margin_cutoff"
                    else:
                        item.tree_admission_reason = admission_reasons[item.variant_id]
                    item.tree_admitted = False
                    item.tree_admission_round = 0
                    item.weight = 0.0
            for row in candidates:
                admitted = row[4]
                if admitted.variant_id in selected_ids - previous_selected:
                    write_trace_admission_row(
                        writer,
                        iteration=final_iteration + 1,
                        admitted_count=sum(1 for item in variants if item.tree_admitted),
                        candidate_count=len(candidates),
                        admitted=admitted,
                    )
            if selected_ids == previous_selected:
                if final_pruning:
                    break
                stop_reason = "admission_set_stable" if selected_ids else "no_candidate_passed"
                if admission_policy == "cumulative":
                    break
                final_pruning = True
                continue
            if final_pruning:
                final_pruning_rounds += 1
            else:
                final_iteration += 1
                if final_iteration >= max_admission_rounds:
                    stop_reason = "max_admission_rounds"
                    final_pruning = True
            tree, tree_distance_label, tree_diffusion_source = build_predict_tree(variants, **tree_options)
    selected = {item.variant_id for item in variants if item.tree_admitted}
    for item in variants:
        item.weight = active_variant_weight(item) if item.tree_admitted else 0.0
    weight_path = out_dir / f"{args.sample_id}_predict_variant_weights.tsv"
    tree_path = out_dir / f"{args.sample_id}_predict_tree.nwk"
    tree_variant_tsv_path = out_dir / f"{args.sample_id}_predict_tree_variants.tsv"
    tree_variant_list_path = out_dir / f"{args.sample_id}_predict_tree_variation_list.txt"
    summary_path = out_dir / f"{args.sample_id}_predict_em_summary.json"

    write_weight_table(weight_path, variants, selected)
    tree_path.write_text(newick_from_tree(tree, kept_spots) + "\n")
    tree_variant_count = write_tree_variant_lists(tree_variant_tsv_path, tree_variant_list_path, variants)
    summary = {
        "sample_id": args.sample_id,
        "variant_count": len(variants),
        "selected_count": len(selected),
        "tree_admitted_count": len(selected),
        "initial_variant_count": len(initial_pool),
        **solid_variant_audit,
        "tree_method": tree_method,
        "tree_linkage_requested_method": tree_linkage_requested_method,
        "tree_linkage_method": tree_linkage_method,
        "tree_linkage_admission_method": tree_linkage_method,
        "tree_distance": tree_distance_label,
        "tree_variant_weight_mode": "uniform" if uniform_jaccard else "native",
        "tree_vaf_model": "native",
        "tree_diffusion_source": tree_diffusion_source,
        "tree_spatial_distance_requested_mode": tree_spatial_distance_requested_mode,
        "tree_spatial_distance_mode": tree_spatial_distance_mode,
        "tree_pairwise_evidence_active": tree_pairwise_evidence_active,
        "tree_spatial_distance_modality_gate": tree_spatial_distance_modality_gate,
        "tree_spatial_distance_embedding_metadata": embedding_metadata_status,
        "tree_spatial_distance_pair_evidence": (
            "harmonic_mean" if tree_pairwise_evidence_active else "minimum"
        ),
        "tree_spatial_distance_normalization": (
            "per_spot_pair_evidence_weighted_max_signal_then_nonzero_median"
            if uniform_jaccard
            else "per_spot_pair_comparable_evidence"
            if tree_pairwise_evidence_active
            else "global_used_variant_weight"
        ),
        "tree_spatial_distance_no_evidence": (
            "distance_1_before_median_scaling" if uniform_jaccard
            else "maximum_distance_1" if tree_pairwise_evidence_active else "zero_contribution"
        ),
        "tree_spatial_distance_rank_prior_source": (
            "inactive"
            if not tree_rank_prior_active
            else (
                "somatic_weight_tsv_candidate_rank_prior"
                if somatic_weight_match_count > 0
                else "equal_fallback"
            )
        ),
        "tree_spatial_distance_rank_prior_outlier_rule": (
            "fixed_cap_for_all_tree_builds" if tree_rank_prior_active else "inactive"
        ),
        "tree_spatial_distance_rank_prior_iqr_multiplier": (
            SPATIAL_PAIRWISE_RANK_PRIOR_IQR_MULTIPLIER
        ),
        "tree_spatial_distance_rank_prior_cap_median_multiplier": (
            SPATIAL_PAIRWISE_RANK_PRIOR_CAP_MEDIAN_MULTIPLIER
        ),
        "tree_spatial_distance_rank_prior_weighting": (
            "candidate_rank_prior/median_prior; cap at 3.0 in every tree build"
            if tree_rank_prior_active
            else "inactive"
        ),
        "tree_spatial_distance_variant_quality_used": False,
        "tree_variant_rank_prior_active": tree_rank_prior_active,
        "tree_variant_rank_prior_source": (
            "inactive"
            if not tree_rank_prior_active
            else (
                "somatic_weight_tsv_candidate_rank_prior"
                if somatic_weight_match_count > 0
                else "equal_fallback"
            )
        ),
        "tree_variant_rank_prior_cap_median_multiplier": (
            SPATIAL_PAIRWISE_RANK_PRIOR_CAP_MEDIAN_MULTIPLIER
        ),
        "tree_variant_rank_prior_scope": (
            "requested_pairwise_evidence_all_modalities_all_tree_builds"
            if tree_rank_prior_active
            else "inactive"
        ),
        "tree_spatial_hierarchy_active": tree_spatial_hierarchy_active,
        "tree_spatial_hierarchy_source": (
            "none"
            if not tree_spatial_hierarchy_active
            else "encode_embedding_column_standardized_euclidean"
        ),
        "tree_spatial_hierarchy_share": (
            0.0
            if not tree_spatial_hierarchy_active
            else SPATIAL_HIERARCHY_SHARE
        ),
        "tree_spatial_hierarchy_fusion": (
            "none"
            if not tree_spatial_hierarchy_active
            else "median_scaled_root_weighted_sum_of_squares"
        ),
        "tree_variant_locus_window_bp": int(tree_variant_locus_window_bp),
        "tree_variant_locus_normalization_power": float(tree_variant_locus_normalization_power),
        "tree_variant_locus_min_size": int(tree_variant_locus_min_size),
        "tree_variant_locus_effective_min_size": max(2, int(tree_variant_locus_min_size)),
        "tree_variant_locus_total_weight_cap": float(max(1, int(tree_variant_locus_min_size) - 1)),
        "tree_variant_locus_weight_rule": "((minimum_locus_size-1)/m)^power_when_m_ge_minimum",
        "tree_embedding_used": tree_diffusion_source == "embedding_diffusion",
        "tree_embedding_diffusion_neighbor_k": int(tree_embedding_neighbor_k),
        "tree_embedding_diffusion_strength": float(tree_embedding_diffusion_strength),
        "tree_embedding_diffusion_steps": int(tree_embedding_diffusion_steps),
        "tree_embedding_diffusion_sigma_multiplier": float(
            tree_embedding_diffusion_sigma_multiplier
        ),
        "somatic_weight_tsv": None if args.somatic_weight_tsv is None else str(args.somatic_weight_tsv),
        "somatic_weight_positive_match_count": int(somatic_weight_match_count),
        "genome_detection_alt_prob": float(args.genome_detection_alt_prob),
        "tree_admission_max_rounds": int(args.tree_admission_max_rounds),
        "tree_admission_min_branch_frac": float(args.tree_admission_min_branch_frac),
        "tree_admission_margin_reference": str(args.tree_admission_margin_reference),
        "tree_admission_max_p_out": float(args.tree_admission_max_p_out),
        "tree_admission_policy": admission_policy,
        "tree_admission_max_admitted": max_candidate_admitted,
        "tree_candidate_admitted_count": sum(
            1
            for item in variants
            if item.list_source != "initial" and not item.solid_somatic and item.tree_admitted
        ),
        "tree_solid_somatic_admitted_count": sum(
            1 for item in variants if item.solid_somatic and item.tree_admitted
        ),
        "autosomal_wt_depth_scale": float(AUTOSOMAL_WT_DEPTH_SCALE),
        "autosomal_alt_count_scale": float(AUTOSOMAL_ALT_COUNT_SCALE),
        "autosomal_alt_af_exponent": float(AUTOSOMAL_ALT_AF_EXPONENT),
        "spot_count": len(kept_spots),
        "tree_variant_list_count": int(tree_variant_count),
        "iterations": final_iteration,
        "final_pruning_rounds": final_pruning_rounds,
        "stop_reason": stop_reason,
        "somatic_matrix": str(args.somatic_matrix),
        "candidate_somatic_matrix": str(args.candidate_somatic_matrix),
        "jobs": int(max(1, int(args.jobs))),
        "outputs": {
            "trace_tsv": str(trace_path),
            "weight_tsv": str(weight_path),
            "tree_variant_tsv": str(tree_variant_tsv_path),
            "tree_variation_list": str(tree_variant_list_path),
            "tree_newick": str(tree_path),
        },
    }
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(f"[INFO] predict EM tree: {tree_path}")
    print(f"[INFO] predict EM variant weights: {weight_path}")
    print(f"[INFO] predict EM tree variants: {tree_variant_tsv_path}")
    print(f"[INFO] predict EM summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
