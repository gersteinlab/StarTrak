from __future__ import annotations

import numpy as np


def variant_max_axis_span(coords: np.ndarray, depth: np.ndarray) -> float:
    """Maximum axis span among this variant's DP-positive spots only."""
    coords = np.asarray(coords, dtype=np.float64)
    depth = np.asarray(depth)
    if coords.ndim != 2 or coords.shape[1] == 0 or depth.shape != (coords.shape[0],):
        raise ValueError("Coordinates and variant depth must align as [N,D] and [N].")
    covered_coords = coords[depth > 0]
    if covered_coords.shape[0] < 2 or not np.isfinite(covered_coords).all():
        raise ValueError("Variant reference requires at least two finite DP-positive spot coordinates.")
    span = float(np.ptp(covered_coords, axis=0).max())
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError("Variant DP-positive reference coordinates have zero or invalid maximum axis span.")
    return span


def normalize_coordinates(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    coords = coords - np.nanmean(coords, axis=0)
    span = np.nanmax(coords, axis=0) - np.nanmin(coords, axis=0)
    scale = float(np.nanmax(span))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Spot coordinates have zero or invalid spatial span.")
    return coords / scale


def dense_distance(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    sq_norm = np.sum(coords * coords, axis=1, dtype=np.float32)
    dist = -2.0 * (coords @ coords.T)
    dist += sq_norm[:, None]
    dist += sq_norm[None, :]
    np.maximum(dist, 0.0, out=dist)
    np.sqrt(dist, out=dist)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32, copy=False)


def energy_from_signed(
    signed: np.ndarray,
    dist: np.ndarray,
) -> float:
    if len(signed) <= 1:
        return 0.0
    signed = np.asarray(signed, dtype=np.float32)
    return max(-float(signed @ (dist @ signed)), 0.0)


def energy_from_signed_batch(signed: np.ndarray, dist: np.ndarray) -> np.ndarray:
    if signed.shape[1] <= 1:
        return np.zeros((signed.shape[0],), dtype=np.float64)
    signed = np.asarray(signed, dtype=np.float32)
    projected = signed @ dist
    values = -np.sum(projected * signed, axis=1, dtype=np.float64)
    return np.maximum(values, 0.0)


def read_event_energy_distance(
    ad: np.ndarray,
    wt: np.ndarray,
    dist: np.ndarray,
) -> float:
    alt_total = float(np.sum(ad))
    wt_total = float(np.sum(wt))
    if alt_total <= 0.0 or wt_total <= 0.0:
        return 0.0
    signed = ad / alt_total - wt / wt_total
    return energy_from_signed(signed, dist)


def read_event_energy_calibration(
    ad_full: np.ndarray,
    dp_full: np.ndarray,
    distance_matrix: np.ndarray,
    *,
    n_sim: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    if distance_matrix.shape != (len(dp_full), len(dp_full)):
        raise ValueError("Distance matrix shape does not match variant count vector length.")
    wt_full = np.maximum(dp_full - ad_full, 0.0)
    covered = dp_full > 0
    if not np.any(covered):
        return 0.0, 0.0, float("nan"), float("nan")
    if float(np.sum(ad_full[covered])) <= 0.0 or float(np.sum(wt_full[covered])) <= 0.0:
        return 0.0, 0.0, float("nan"), float("nan")
    observed = read_event_energy_distance(ad_full, wt_full, distance_matrix)
    n_sim = int(n_sim)
    alt_reads = int(round(float(np.sum(ad_full))))
    population = np.rint(dp_full).astype(np.int64)
    total_reads = int(population.sum())
    if total_reads <= 0:
        return observed, 0.0, float("nan"), float("nan")
    alt_reads = int(min(max(alt_reads, 0), total_reads))
    if n_sim > 0 and 0 < alt_reads < total_reads:
        sim_ad = rng.multivariate_hypergeometric(population, alt_reads, size=n_sim).astype(
            np.float32,
            copy=False,
        )
        dp = np.asarray(dp_full, dtype=np.float32)
        sim_wt = np.maximum(dp[None, :] - sim_ad, 0.0)
        alt_total = sim_ad.sum(axis=1, keepdims=True, dtype=np.float32)
        wt_total = sim_wt.sum(axis=1, keepdims=True, dtype=np.float32)
        signed = sim_ad / np.maximum(alt_total, 1.0) - sim_wt / np.maximum(wt_total, 1.0)
        null_values = energy_from_signed_batch(signed, distance_matrix)
    elif n_sim > 0:
        null_values = np.zeros((n_sim,), dtype=np.float64)
    else:
        null_values = np.zeros((0,), dtype=np.float64)
    null_mean = float(np.mean(null_values)) if n_sim > 0 else float("nan")
    null_sd = float(np.std(null_values, ddof=1)) if n_sim > 1 else float("nan")
    if null_sd > 0.0 and np.isfinite(null_sd):
        z_score = (observed - null_mean) / null_sd
    else:
        z_score = float("inf") if observed > null_mean else 0.0
    return observed, z_score, null_mean, null_sd
