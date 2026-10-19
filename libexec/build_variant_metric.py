#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import math
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable, TextIO

import numpy as np
from scipy.special import ndtri
from scipy.spatial.distance import cdist

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from spVarpy import defaults
from spVarpy.spatial_null import (
    normalize_coordinates,
    read_event_energy_calibration,
    variant_max_axis_span,
)
from spVarpy.variant_quality import load_variant_quality_failures, variant_quality_key
from utils import detect_pixel_start, norm_pixel_name
from libexec.mm_scope import is_mm_variant, ranking_groups

OUTPUT_COLUMNS = [
    "variant",
    "type",
    "n_alt_position",
    "m_wt_position",
    "energy_distance",
    "energy_z_score",
    "combined_energy_distance_score",
    "null_distribution_mean",
    "null_distribution_sd",
]
BASE_OUTPUT_COLUMNS = [
    "variant",
    "type",
    "n_alt_position",
    "m_wt_position",
    "energy_distance",
    "energy_z_score",
    "null_distribution_mean",
    "null_distribution_sd",
]
LEGACY_OUTPUT_COLUMNS = BASE_OUTPUT_COLUMNS[:6]
COMBINED_ENERGY_DISTANCE_ALPHA = 0.5
MIN_ALT_POSITION = 10
MIN_WT_POSITION = 10


def open_text(path: str | Path) -> TextIO:
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build varanno-stage per-variant spatial metric TSV from an RNA varmat."
    )
    parser.add_argument("--matrix", required=True, help="RNA_var_mat.txt(.gz) with AD/DP spot cells.")
    parser.add_argument(
        "--mm-matrix",
        default=None,
        help="Optional multiple-mapping RNA_var_mat.txt(.gz). Rows are appended with type=multimapping.",
    )
    parser.add_argument("--spot-meta", default=None, help="Spot metadata TSV with spot and spatial columns.")
    parser.add_argument(
        "--no-spatial",
        action="store_true",
        help="Build a non-spatial metric from read-count support only; does not require spot coordinates.",
    )
    parser.add_argument("--annotated-vcf", required=True, help="varanno annotated VCF(.gz) with IN_VCF/IN_RNAEDIT info.")
    parser.add_argument(
        "--variant-quality-tsv",
        default=None,
        help="Optional RNA variant quality TSV. Rows with status != PASS are excluded from the metric.",
    )
    parser.add_argument("--out-tsv", required=True, help="Output variant metric TSV.")
    parser.add_argument("--mm-ranking", choices=("exclude", "separate", "joint"), default="separate",
                        help="MM score normalization scope; joint is used only for multi_mapping4lineage.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Reuse complete rows, skip their variant IDs, "
            "and atomically publish the completed output. Incompatible or malformed caches are rejected."
        ),
    )
    parser.add_argument("--coord-x", default=None, help="Coordinate column for x. Default: imageX if present, else X.")
    parser.add_argument("--coord-y", default=None, help="Coordinate column for y. Default: imageY if present, else Y.")
    parser.add_argument("--n-sim", type=int, default=defaults.SPATIAL_METRIC_N_SIM, help="Depth-aware null simulations per variant.")
    parser.add_argument("--jobs", type=int, default=defaults.STANDALONE_THREADS, help="Worker processes for per-variant metric computation.")
    parser.add_argument("--batch-size", type=int, default=20, help="Variant rows sent to each worker task.")
    parser.add_argument("--seed", type=int, default=defaults.env_seed(), help="Random seed.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional debugging limit on matrix rows.")
    parser.add_argument("--log-every", type=int, default=100000, help="Progress logging interval.")
    return parser.parse_args()


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


@contextmanager
def atomic_metric_output(path: Path):
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def rewrite_metric_output(path: Path, rows: list[list[str]], columns: list[str] | None = None) -> None:
    with atomic_metric_output(path) as tmp_path:
        with open(tmp_path, "w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(columns or OUTPUT_COLUMNS)
            writer.writerows(rows)


def parse_metric_float(value: object) -> float:
    try:
        out = float(str(value).strip())
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def normalize_metric_rows(header: list[str], rows: list[list[str]]) -> list[list[str]]:
    index = {name: pos for pos, name in enumerate(header)}
    normalized: list[list[str]] = []
    for row in rows:
        out = []
        for column in OUTPUT_COLUMNS:
            if column == "combined_energy_distance_score":
                out.append("")
            elif column in index and index[column] < len(row):
                out.append(row[index[column]])
            else:
                out.append("nan")
        normalized.append(out)
    return normalized


def add_combined_energy_distance_score(path: Path, mm_ranking: str = "separate") -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration:
            return
        rows = [row for row in reader if row and row[0]]
    if not rows:
        rewrite_metric_output(path, [], OUTPUT_COLUMNS)
        return
    rows = normalize_metric_rows(header, rows)
    ed_idx = OUTPUT_COLUMNS.index("energy_distance")
    z_idx = OUTPUT_COLUMNS.index("energy_z_score")
    combined_idx = OUTPUT_COLUMNS.index("combined_energy_distance_score")
    scoped = [{"variant": row[0], "type": row[1], "row": row} for row in rows]
    groups = ranking_groups(scoped, mm_ranking)
    if mm_ranking == "exclude":
        rows = [item["row"] for item in groups[0]]
    for group in groups:
        valid = [item["row"] for item in group
                 if math.isfinite(parse_metric_float(item["row"][ed_idx]))
                 and math.isfinite(parse_metric_float(item["row"][z_idx]))]
        total = len(valid)
        alpha = COMBINED_ENERGY_DISTANCE_ALPHA
        for rank, row in enumerate(sorted(valid, key=lambda row: parse_metric_float(row[ed_idx]), reverse=True), start=1):
            p = (total - rank + 0.5) / total
            p = min(max(p, 1e-15), 1.0 - 1e-15)
            ed_rank_z = float(ndtri(p))
            z_score = parse_metric_float(row[z_idx])
            row[combined_idx] = f"{z_score + alpha * ed_rank_z:.12g}"
    for row in rows:
        if not row[combined_idx]:
            row[combined_idx] = "nan"
    rewrite_metric_output(path, rows, OUTPUT_COLUMNS)


def load_existing_metric_output(path: Path) -> tuple[list[list[str]], bool]:
    if not path.exists() or path.stat().st_size == 0:
        return [], False

    rows: list[list[str]] = []
    with open(path, "r", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration:
            return [], False
        if not set(LEGACY_OUTPUT_COLUMNS).issubset(header):
            raise SystemExit(
                f"Cannot resume {path}: missing required metric columns; "
                "rebuild without --resume."
            )
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header) or not row[0]:
                raise SystemExit(f"Cannot resume {path}: incomplete metric row at line {line_number}.")
            rows.append(normalize_metric_rows(header, [row])[0])
    return rows, True


def metric_row_matches_type(row: list[str], forced_type: str | None) -> bool:
    if len(row) < 2:
        return False
    if forced_type is None:
        return row[1] != "multimapping"
    return row[1] == forced_type


def strip_mm_variant_prefix(value: str) -> str:
    text = str(value).strip()
    return text[3:] if text.startswith("mm_") else text


def resume_rows_for_matrix(rows: list[list[str]], forced_type: str | None) -> tuple[str | None, set[str], int]:
    relevant = [row for row in rows if metric_row_matches_type(row, forced_type)]
    if not relevant:
        return None, set(), 0
    completed_variants = {strip_mm_variant_prefix(row[0]) for row in relevant if row and row[0]}
    return relevant[-1][0], completed_variants, len(relevant)


def normalize_chrom(chrom: str) -> str:
    value = str(chrom).strip()
    if value.lower().startswith("chr"):
        value = value[3:]
    if value in {"M", "MT", "m", "mt"}:
        return "M"
    return value


def variant_key(value: str) -> str | None:
    parts = str(value).strip().split(":")
    if len(parts) != 4:
        return None
    chrom, pos, ref, alt = parts
    if not chrom or not pos or not ref or not alt:
        return None
    return f"{normalize_chrom(chrom)}:{pos}:{ref.upper()}:{alt.upper()}"


def vcf_variant_key(chrom: str, pos: str, ref: str, alt: str) -> str | None:
    return variant_key(f"{chrom}:{pos}:{ref}:{alt}")


def load_variant_types(vcf_path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open_text(vcf_path) as handle:
        for raw_line in handle:
            if not raw_line or raw_line.startswith("#"):
                continue
            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) < 8:
                continue
            chrom, pos, ref, alt_text, info = fields[0], fields[1], fields[3], fields[4], fields[7]
            info_items = set(item.split("=", 1)[0] for item in info.split(";") if item and item != ".")
            type_parts: list[str] = []
            if "IN_VCF" in info_items or "AF" in info_items:
                type_parts.append("snp")
            if "IN_RNAEDIT" in info_items or "IN_REDI" in info_items:
                type_parts.append("RNAedit")
            variant_type = "_".join(type_parts) if type_parts else "somatic"
            for alt in alt_text.split(","):
                key = vcf_variant_key(chrom, pos, ref, alt)
                if key is not None:
                    out[key] = variant_type
    log(f"[INFO] loaded variant annotations={len(out)} from {vcf_path}")
    return out


def choose_coord_columns(header: list[str], coord_x: str | None, coord_y: str | None) -> tuple[str, str]:
    if coord_x is None:
        coord_x = "imageX" if "imageX" in header else "X"
    if coord_y is None:
        coord_y = "imageY" if "imageY" in header else "Y"
    missing = [col for col in ("spot", coord_x, coord_y) if col not in header]
    if missing:
        raise SystemExit(f"Missing required spot metadata columns: {missing}")
    return coord_x, coord_y


def load_spot_coordinates(
    spot_meta_path: str | Path,
    coord_x: str | None,
    coord_y: str | None,
) -> tuple[dict[str, tuple[float, float]], str, str]:
    with open_text(spot_meta_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise SystemExit(f"Empty spot metadata: {spot_meta_path}")
        chosen_x, chosen_y = choose_coord_columns(reader.fieldnames, coord_x, coord_y)
        out: dict[str, tuple[float, float]] = {}
        for row in reader:
            spot = norm_pixel_name(row.get("spot", ""))
            if not spot:
                continue
            try:
                x = float(row[chosen_x])
                y = float(row[chosen_y])
            except (TypeError, ValueError, KeyError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                out[spot] = (x, y)
    if not out:
        raise SystemExit(f"No usable spot coordinates loaded from {spot_meta_path}")
    return out, chosen_x, chosen_y


def parse_ad_dp_cells(fields: list[str], matrix_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ad = np.zeros(len(matrix_indices), dtype=np.float64)
    dp = np.zeros(len(matrix_indices), dtype=np.float64)
    for out_idx, matrix_idx in enumerate(matrix_indices):
        if matrix_idx >= len(fields):
            continue
        value = fields[matrix_idx]
        if not value or "/" not in value:
            continue
        left, right = value.split("/", 1)
        try:
            ad_value = float(left) if left else 0.0
            dp_value = float(right) if right else 0.0
        except ValueError:
            continue
        if ad_value < 0 or dp_value <= 0:
            continue
        if ad_value > dp_value:
            ad_value = dp_value
        ad[out_idx] = ad_value
        dp[out_idx] = dp_value
    return ad, dp


def support_counts(ad_full: np.ndarray, dp_full: np.ndarray) -> tuple[int, int]:
    wt_full = np.maximum(dp_full - ad_full, 0.0)
    return int(np.sum(ad_full > 0)), int(np.sum(wt_full > 0))


def metric_for_row(
    ad_full: np.ndarray,
    dp_full: np.ndarray,
    distance_matrix: np.ndarray,
    n_sim: int,
    rng: np.random.Generator,
    *,
    coordinates: np.ndarray,
) -> tuple[int, int, float, float, float, float]:
    n_alt_position, m_wt_position = support_counts(ad_full, dp_full)
    span = variant_max_axis_span(coordinates, dp_full)
    observed, z_score, null_mean, null_sd = read_event_energy_calibration(
        ad_full,
        dp_full,
        distance_matrix,
        n_sim=n_sim,
        rng=rng,
    )
    # Calibration is linear in distance, so one shared distance matrix plus this per-variant span rescaling suffices.
    return n_alt_position, m_wt_position, observed / span, z_score, null_mean / span, null_sd / span


def nonspatial_metric_for_row(ad_full: np.ndarray, dp_full: np.ndarray) -> tuple[int, int, float, float, float, float]:
    wt_full = np.maximum(dp_full - ad_full, 0.0)
    n_alt_position, m_wt_position = support_counts(ad_full, dp_full)
    covered = dp_full > 0
    if not np.any(covered):
        return n_alt_position, m_wt_position, 0.0, 0.0, float("nan"), float("nan")

    ad = ad_full[covered]
    dp = dp_full[covered]
    wt = wt_full[covered]
    total_alt = float(np.sum(ad))
    total_wt = float(np.sum(wt))
    total_depth = float(np.sum(dp))
    if total_alt <= 0.0 or total_wt <= 0.0 or total_depth <= 0.0:
        return n_alt_position, m_wt_position, 0.0, 0.0, float("nan"), float("nan")

    vaf = ad / np.maximum(dp, 1.0)
    weighted_mean = total_alt / total_depth
    weighted_var = float(np.average((vaf - weighted_mean) ** 2, weights=np.maximum(dp, 1.0)))
    support_balance = math.sqrt(max(n_alt_position, 1) * max(m_wt_position, 1)) / max(len(dp), 1)
    read_balance = math.sqrt(total_alt * total_wt) / total_depth
    observed = math.log1p(total_alt) * max(weighted_var, 1e-6) * support_balance
    z_score = math.log1p(total_alt) * support_balance * read_balance
    return n_alt_position, m_wt_position, observed, z_score, float("nan"), float("nan")


_WORKER_CONTEXT: dict[str, object] = {}


def metric_result_from_line(
    *,
    line: str,
    row_number: int,
    variant_idx: int,
    matrix_idx_arr: np.ndarray,
    distance_matrix: np.ndarray,
    coordinates: np.ndarray,
    variant_types: dict[str, str],
    failed_quality: dict[str, str],
    forced_type: str | None,
    n_sim: int,
    rng: np.random.Generator,
    no_spatial: bool = False,
) -> list[object] | None:
    fields = line.rstrip("\n").split("\t")
    if variant_idx >= len(fields):
        return None
    variant = fields[variant_idx]
    key = variant_quality_key(variant)
    if key is not None and key in failed_quality:
        return None
    ad, dp = parse_ad_dp_cells(fields, matrix_idx_arr)
    n_alt_position, m_wt_position = support_counts(ad, dp)
    if n_alt_position < MIN_ALT_POSITION or m_wt_position < MIN_WT_POSITION:
        return None
    if no_spatial:
        n_alt_position, m_wt_position, observed, z_score, null_mean, null_sd = nonspatial_metric_for_row(ad, dp)
    else:
        n_alt_position, m_wt_position, observed, z_score, null_mean, null_sd = metric_for_row(
            ad_full=ad,
            dp_full=dp,
            distance_matrix=distance_matrix,
            n_sim=n_sim,
            rng=rng,
            coordinates=coordinates,
        )
    if forced_type is None:
        annot_key = variant_key(variant)
        variant_type = variant_types.get(annot_key, "somatic") if annot_key is not None else "somatic"
        out_variant = variant
    else:
        variant_type = forced_type
        out_variant = f"mm_{variant}" if str(forced_type) == "multimapping" else variant
    return [
        out_variant,
        variant_type,
        n_alt_position,
        m_wt_position,
        f"{observed:.12g}",
        f"{z_score:.12g}",
        "",
        f"{null_mean:.12g}",
        f"{null_sd:.12g}",
    ]


def variant_from_matrix_line(line: str, variant_idx: int) -> str:
    fields = line.rstrip("\n").split("\t")
    if variant_idx >= len(fields):
        return ""
    return fields[variant_idx]


def init_metric_worker(context: dict[str, object]) -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def row_seed_sequence(seed: int, matrix_id: int, row_number: int) -> np.random.SeedSequence:
    row = int(row_number)
    return np.random.SeedSequence(
        [
            int(seed) & 0xFFFFFFFF,
            int(matrix_id) & 0xFFFFFFFF,
            row & 0xFFFFFFFF,
            (row >> 32) & 0xFFFFFFFF,
        ]
    )


def process_metric_batch(batch: list[tuple[int, str]]) -> tuple[int, list[list[object]]]:
    context = _WORKER_CONTEXT
    seed = int(context["seed"])
    matrix_id = int(context["matrix_id"])
    out: list[list[object]] = []
    for row_number, line in batch:
        rng = np.random.default_rng(row_seed_sequence(seed, matrix_id, row_number))
        result = metric_result_from_line(
            line=line,
            row_number=row_number,
            variant_idx=int(context["variant_idx"]),
            matrix_idx_arr=context["matrix_idx_arr"],  # type: ignore[arg-type]
            distance_matrix=context["distance_matrix"],  # type: ignore[arg-type]
            coordinates=context["coordinates"],  # type: ignore[arg-type]
            variant_types=context["variant_types"],  # type: ignore[arg-type]
            failed_quality=context["failed_quality"],  # type: ignore[arg-type]
            forced_type=context["forced_type"],  # type: ignore[arg-type]
            n_sim=int(context["n_sim"]),
            rng=rng,
            no_spatial=bool(context["no_spatial"]),
        )
        if result is not None:
            out.append(result)
    last_row_number = batch[-1][0] if batch else 0
    return last_row_number, out


def batched_rows(
    handle: Iterable[str],
    *,
    max_rows: int | None,
    batch_size: int,
    skip_rows: int = 0,
    variant_idx: int = 0,
    skip_variants: set[str] | None = None,
) -> Iterable[list[tuple[int, str]]]:
    batch: list[tuple[int, str]] = []
    for row_number, line in enumerate(handle, start=1):
        if max_rows is not None and row_number > max_rows:
            break
        if row_number <= skip_rows:
            continue
        if skip_variants and variant_from_matrix_line(line, variant_idx) in skip_variants:
            continue
        batch.append((row_number, line))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def write_matrix_metrics(
    *,
    matrix_path: str | Path,
    writer: csv.writer,
    spot_coords: dict[str, tuple[float, float]],
    variant_types: dict[str, str],
    failed_quality: dict[str, str],
    forced_type: str | None,
    n_sim: int,
    seed: int,
    matrix_id: int,
    jobs: int,
    batch_size: int,
    max_rows: int | None,
    log_every: int,
    no_spatial: bool,
    resume_last_variant: str | None = None,
    resume_completed_variants: set[str] | None = None,
) -> tuple[int, int]:
    rows_seen = 0
    rows_written = 0
    skip_rows = 0
    skip_variants: set[str] = set()
    with open_text(matrix_path) as matrix_handle:
        header = matrix_handle.readline().rstrip("\n").split("\t")
        if len(header) < 4:
            raise SystemExit(f"Matrix header has fewer than four columns: {matrix_path}")
        lower = [item.strip().lower() for item in header]
        if "vcfvar" in lower:
            variant_idx = lower.index("vcfvar")
        elif "variation" in lower:
            variant_idx = lower.index("variation")
        elif len(header) > 1:
            variant_idx = 1
        else:
            variant_idx = 0

        spot_start = detect_pixel_start(header)
        matrix_indices: list[int] = []
        coord_rows: list[tuple[float, float]] = []
        for idx, spot in enumerate(header[spot_start:], start=spot_start):
            if no_spatial:
                matrix_indices.append(idx)
                coord_rows.append((0.0, 0.0))
                continue
            coord = spot_coords.get(norm_pixel_name(spot))
            if coord is None:
                continue
            matrix_indices.append(idx)
            coord_rows.append(coord)
        if not matrix_indices:
            raise SystemExit(f"No matrix spot columns matched the spot metadata: {matrix_path}")
        matrix_idx_arr = np.array(matrix_indices, dtype=np.int32)
        coords = np.array(coord_rows, dtype=np.float64)
        if no_spatial:
            distance_matrix = np.empty((0, 0), dtype=np.float32)
        else:
            try:
                coords = normalize_coordinates(coords)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
            # cdist on the raw differences avoids cancellation when the covered region is tiny relative to the sample extent.
            distance_matrix = cdist(coords, coords).astype(np.float32)
            distance_matrix.setflags(write=False)
        log(f"[INFO] matched matrix spots={len(matrix_idx_arr)}/{len(header) - spot_start}: {matrix_path}")

        skip_variants = set(resume_completed_variants or set())
        if skip_variants:
            log(
                f"[INFO] resume variant metric type={forced_type or 'annotated'} "
                f"will skip {len(skip_variants)} already written variants by ID"
            )

        jobs = max(1, int(jobs))
        batch_size = max(1, int(batch_size))
        if jobs <= 1:
            for row_number, line in enumerate(matrix_handle, start=1):
                if max_rows is not None and row_number > max_rows:
                    break
                if row_number <= skip_rows:
                    continue
                if skip_variants and variant_from_matrix_line(line, variant_idx) in skip_variants:
                    continue
                rows_seen = row_number
                rng = np.random.default_rng(row_seed_sequence(seed, matrix_id, row_number))
                result = metric_result_from_line(
                    line=line,
                    row_number=row_number,
                    variant_idx=variant_idx,
                    matrix_idx_arr=matrix_idx_arr,
                    distance_matrix=distance_matrix,
                    coordinates=coords,
                    variant_types=variant_types,
                    failed_quality=failed_quality,
                    forced_type=forced_type,
                    n_sim=n_sim,
                    rng=rng,
                    no_spatial=no_spatial,
                )
                if result is not None:
                    writer.writerow(result)
                    rows_written += 1
                if log_every > 0 and rows_seen % log_every == 0:
                    log(
                        f"[INFO] metric rows processed={rows_seen}, written={rows_written}, "
                        f"type={forced_type or 'annotated'}"
                    )
            return rows_seen, rows_written

        context = {
            "seed": int(seed),
            "matrix_id": int(matrix_id),
            "variant_idx": int(variant_idx),
            "matrix_idx_arr": matrix_idx_arr,
            "distance_matrix": distance_matrix,
            "coordinates": coords,
            "variant_types": variant_types,
            "failed_quality": failed_quality,
            "forced_type": forced_type,
            "n_sim": int(n_sim),
            "no_spatial": bool(no_spatial),
        }
        start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        pool_context = mp.get_context(start_method)
        next_log = int(log_every) if log_every > 0 else 0
        log(f"[INFO] variant metric parallel jobs={jobs}, batch_size={batch_size}, start_method={start_method}")
        with pool_context.Pool(processes=jobs, initializer=init_metric_worker, initargs=(context,)) as pool:
            for batch_rows_seen, result_rows in pool.imap_unordered(
                process_metric_batch,
                batched_rows(
                    matrix_handle,
                    max_rows=max_rows,
                    batch_size=batch_size,
                    skip_rows=skip_rows,
                    variant_idx=variant_idx,
                    skip_variants=skip_variants,
                ),
                chunksize=1,
            ):
                rows_seen = max(rows_seen, int(batch_rows_seen))
                for result in result_rows:
                    writer.writerow(result)
                rows_written += len(result_rows)
                if next_log > 0 and rows_seen >= next_log:
                    log(
                        f"[INFO] metric rows processed={rows_seen}, written={rows_written}, "
                        f"type={forced_type or 'annotated'}"
                    )
                    while next_log > 0 and rows_seen >= next_log:
                        next_log += int(log_every)
    return rows_seen, rows_written


def main() -> int:
    args = parse_args()
    variant_types = load_variant_types(args.annotated_vcf)
    failed_quality = load_variant_quality_failures(args.variant_quality_tsv)
    if failed_quality:
        log(f"[INFO] loaded RNA variant quality failures={len(failed_quality)} from {args.variant_quality_tsv}")
    if args.no_spatial:
        spot_coords = {}
        log("[INFO] no-spatial variant metric mode; using all matrix cells without coordinates")
    else:
        if not args.spot_meta:
            raise SystemExit("--spot-meta is required unless --no-spatial is set.")
        spot_coords, coord_x, coord_y = load_spot_coordinates(args.spot_meta, args.coord_x, args.coord_y)
        log(f"[INFO] loaded spot coordinates={len(spot_coords)} using {coord_x}/{coord_y}")

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[list[str]] = []
    if args.resume:
        existing_rows, _ = load_existing_metric_output(out_path)
        if args.mm_ranking == "exclude" or not args.mm_matrix:
            existing_rows = [row for row in existing_rows
                             if not is_mm_variant({"variant": row[0], "type": row[1]})]
        if existing_rows:
            log(f"[INFO] resume variant metric output: existing_rows={len(existing_rows)} path={out_path}")

    total_written = 0
    with atomic_metric_output(out_path) as work_path:
        with open(work_path, "w", newline="", buffering=1) as out_handle:
            writer = csv.writer(out_handle, delimiter="\t", lineterminator="\n")
            writer.writerow(OUTPUT_COLUMNS)
            writer.writerows(existing_rows)
            resume_last_variant, resume_completed, resume_count = resume_rows_for_matrix(existing_rows, None)
            if args.resume and resume_count:
                log(f"[INFO] resume annotated metric rows={resume_count}")
            _, rows_written = write_matrix_metrics(
                matrix_path=args.matrix,
                writer=writer,
                spot_coords=spot_coords,
                variant_types=variant_types,
                failed_quality=failed_quality,
                forced_type=None,
                n_sim=args.n_sim,
                seed=int(args.seed),
                matrix_id=0,
                jobs=int(args.jobs),
                batch_size=int(args.batch_size),
                max_rows=args.max_rows,
                log_every=args.log_every,
                no_spatial=bool(args.no_spatial),
                resume_last_variant=resume_last_variant,
                resume_completed_variants=resume_completed,
            )
            total_written += rows_written
            if args.mm_matrix and args.mm_ranking != "exclude":
                resume_last_variant, resume_completed, resume_count = resume_rows_for_matrix(existing_rows, "multimapping")
                if args.resume and resume_count:
                    log(f"[INFO] resume multimapping metric rows={resume_count}")
                _, rows_written = write_matrix_metrics(
                    matrix_path=args.mm_matrix,
                    writer=writer,
                    spot_coords=spot_coords,
                    variant_types=variant_types,
                    failed_quality=failed_quality,
                    forced_type="multimapping",
                    n_sim=args.n_sim,
                    seed=int(args.seed),
                    matrix_id=1,
                    jobs=int(args.jobs),
                    batch_size=int(args.batch_size),
                    max_rows=args.max_rows,
                    log_every=args.log_every,
                    no_spatial=bool(args.no_spatial),
                    resume_last_variant=resume_last_variant,
                    resume_completed_variants=resume_completed,
                )
                total_written += rows_written

        add_combined_energy_distance_score(work_path, mm_ranking=args.mm_ranking)
    log(f"[INFO] wrote {out_path}; rows={len(existing_rows) + total_written}; new_rows={total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
