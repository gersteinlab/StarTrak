from __future__ import annotations

import gzip
import csv
import math
import re
import sys
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from . import defaults


PIXEL_RE = re.compile(r"^\d+[_x]\d+$")


def norm_pixel_name(s: object) -> str:
    return str(s).strip().replace("x", "_")


def detect_pixel_start(header: Sequence[str]) -> int:
    header_list = [str(x).strip() for x in header]
    header_lower = [x.lower() for x in header_list]
    if "summaryratio" in header_lower:
        idx = header_lower.index("summaryratio") + 1
        if idx < len(header_list):
            return idx
    if "variation" in header_lower:
        idx = header_lower.index("variation") + 1
        if idx < len(header_list):
            return idx
    for i, h in enumerate(header_list):
        if PIXEL_RE.match(norm_pixel_name(h)):
            return i
    return 1


def open_text_maybe_gzip(path: Union[str, Path]) -> Iterable[str]:
    p = str(path)
    if p == "-":
        return sys.stdin
    if p.endswith(".gz"):
        return gzip.open(p, "rt")
    return open(p, "rt")


def build_knn_graph(x: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    k_eff = min(int(k) + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(arr)
    _, idx = nn.kneighbors(arr, return_distance=True)
    if k_eff > 1:
        return idx[:, 1:]
    return idx[:, :0]


def load_rgb_image(path: Union[str, Path]) -> np.ndarray:
    img_path = Path(path).expanduser().resolve()
    if not img_path.exists():
        raise FileNotFoundError(f"Pathology image not found: {img_path}")
    try:
        import cv2

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        from PIL import Image

        with Image.open(img_path) as im:
            return np.asarray(im.convert("RGB"))


def spot_meta_coords_to_image_frame(
    x: np.ndarray,
    y: np.ndarray,
    image_rgb: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=np.float32).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if image_rgb is None:
        return x_arr, y_arr
    return x_arr, (float(np.asarray(image_rgb).shape[0]) - 1.0 - y_arr).astype(np.float32)


def rank_scale_scores(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    if not bool(np.any(finite)):
        return out
    work = arr[finite]
    if work.shape[0] <= 1:
        out[np.where(finite)[0]] = 0.0
        return out
    mean = float(np.mean(work))
    sd = float(np.std(work, ddof=1))
    if (not np.isfinite(sd)) or sd <= 1e-12:
        out[np.where(finite)[0]] = 0.0
        return out
    out[finite] = (work - mean) / sd
    return out


def zscore_columns(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float32)
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return ((arr - mu) / sd).astype(np.float32)


def sample_image_rgb_features(
    image_rgb: np.ndarray,
    xy: np.ndarray,
    *,
    radius: int = 2,
) -> np.ndarray:
    img = np.asarray(image_rgb, dtype=np.float32)
    coords = np.asarray(xy, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] < 3 or coords.ndim != 2 or coords.shape[1] < 2:
        return np.zeros((coords.shape[0], 0), dtype=np.float32)
    height, width = img.shape[:2]
    out = np.zeros((coords.shape[0], 3), dtype=np.float32)
    for i in range(coords.shape[0]):
        x = int(round(float(coords[i, 0])))
        y = int(round(float(coords[i, 1])))
        x0 = max(0, x - int(radius))
        x1 = min(width, x + int(radius) + 1)
        y0 = max(0, y - int(radius))
        y1 = min(height, y + int(radius) + 1)
        patch = img[y0:y1, x0:x1, :3]
        if patch.size == 0:
            continue
        out[i, :] = patch.reshape(-1, 3).mean(axis=0)
    return out


def _build_highlight_space_payload(
    features: Optional[np.ndarray],
    spot_indices: np.ndarray,
    *,
    knn_k: int,
) -> Optional[Dict[str, np.ndarray]]:
    if features is None or features.size == 0:
        return None
    idx = np.asarray(spot_indices, dtype=np.int32).reshape(-1)
    if features.ndim != 2:
        raise ValueError(f"Highlight ranking features must be 2D, got shape={features.shape}")
    if idx.size != int(features.shape[0]):
        raise ValueError(
            "Highlight ranking feature rows do not match the number of aligned matrix spots: "
            f"{features.shape[0]} vs {idx.size}"
        )
    if idx.size < 2:
        return None
    features_std = zscore_columns(features)
    neighbors = build_knn_graph(
        features_std,
        k=max(1, min(int(knn_k), max(int(features_std.shape[0]) - 1, 1))),
    ).astype(np.int32)
    return {
        "neighbors": neighbors,
        "spot_indices": idx,
    }


def _align_highlight_spot_rows(
    table: pd.DataFrame,
    *,
    key_col: str,
    spot_names: Sequence[str],
) -> Tuple[Optional[pd.DataFrame], np.ndarray]:
    work = table.copy()
    work["_spot_norm"] = work[key_col].astype(str).map(norm_pixel_name)
    work = work.drop_duplicates("_spot_norm", keep="first").set_index("_spot_norm")
    need = [norm_pixel_name(x) for x in spot_names]
    keep_idx = np.asarray([i for i, spot in enumerate(need) if spot in work.index], dtype=np.int32)
    if keep_idx.size == 0:
        return None, keep_idx
    keep_spots = [need[int(i)] for i in keep_idx.tolist()]
    return work.loc[keep_spots].copy(), keep_idx


def load_highlight_embedding_space(
    *,
    embedding_source: str,
    embedding_tsv: Optional[str],
    spot_meta_tsv: Optional[str],
    patho_img: Optional[str],
    spot_names: Sequence[str],
    knn_k: int,
) -> Optional[Dict[str, np.ndarray]]:
    source = str(embedding_source).strip().lower()
    if source == "spatial":
        if spot_meta_tsv is None or str(spot_meta_tsv).strip() == "":
            return None
        meta_df = pd.read_csv(spot_meta_tsv, sep="\t", low_memory=False)
        key_col = "spot" if "spot" in meta_df.columns else ("pixel" if "pixel" in meta_df.columns else None)
        if key_col is None:
            return None
        coord_cols: List[str] = []
        if {"imageX", "imageY"}.issubset(meta_df.columns):
            coord_cols = ["imageX", "imageY"]
        elif {"x_pixel", "y_pixel"}.issubset(meta_df.columns):
            coord_cols = ["x_pixel", "y_pixel"]
        elif {"X", "Y"}.issubset(meta_df.columns):
            coord_cols = ["X", "Y"]
        if not coord_cols:
            return None
        aligned_meta, keep_idx = _align_highlight_spot_rows(meta_df, key_col=key_col, spot_names=spot_names)
        if aligned_meta is None:
            return None
        coords = aligned_meta.loc[:, coord_cols].to_numpy(dtype=np.float32)
        blocks: List[np.ndarray] = []
        coord_block = zscore_columns(coords)
        if coord_block.size > 0:
            blocks.append(coord_block)
        can_sample_image = (
            patho_img is not None
            and str(patho_img).strip() != ""
            and coord_cols in (["imageX", "imageY"], ["x_pixel", "y_pixel"])
        )
        if can_sample_image:
            image_rgb = load_rgb_image(str(patho_img))
            image_x, image_y = spot_meta_coords_to_image_frame(coords[:, 0], coords[:, 1], image_rgb)
            image_coords = np.column_stack([image_x, image_y]).astype(np.float32, copy=False)
            rgb_block = sample_image_rgb_features(image_rgb, image_coords, radius=2)
            rgb_block = zscore_columns(rgb_block)
            if rgb_block.size > 0:
                blocks.append(rgb_block)
        if not blocks:
            return None
        features = np.concatenate(blocks, axis=1).astype(np.float32)
        return _build_highlight_space_payload(features, keep_idx, knn_k=int(knn_k))
    if source != "trained":
        raise ValueError(f"Unsupported highlight embedding source: {embedding_source}")
    if embedding_tsv is None or str(embedding_tsv).strip() == "":
        return None
    emb_df = pd.read_csv(embedding_tsv, sep="\t", low_memory=False)
    if emb_df.shape[1] < 2:
        return None
    aligned_emb, keep_idx = _align_highlight_spot_rows(emb_df, key_col=emb_df.columns[0], spot_names=spot_names)
    if aligned_emb is None:
        return None
    features = aligned_emb.loc[:, emb_df.columns[1:]].to_numpy(dtype=np.float32)
    return _build_highlight_space_payload(features, keep_idx, knn_k=int(knn_k))


def load_highlight_xy_space(
    *,
    spot_meta_tsv: Optional[str],
    spot_names: Sequence[str],
    knn_k: int,
) -> Optional[Dict[str, np.ndarray]]:
    if spot_meta_tsv is None or str(spot_meta_tsv).strip() == "":
        return None
    meta_df = pd.read_csv(spot_meta_tsv, sep="\t", low_memory=False)
    key_col = "spot" if "spot" in meta_df.columns else ("pixel" if "pixel" in meta_df.columns else None)
    if key_col is None:
        return None
    coord_cols: List[str] = []
    if {"X", "Y"}.issubset(meta_df.columns):
        coord_cols = ["X", "Y"]
    elif {"x_pixel", "y_pixel"}.issubset(meta_df.columns):
        coord_cols = ["x_pixel", "y_pixel"]
    elif {"imageX", "imageY"}.issubset(meta_df.columns):
        coord_cols = ["imageX", "imageY"]
    if not coord_cols:
        return None
    aligned_meta, keep_idx = _align_highlight_spot_rows(meta_df, key_col=key_col, spot_names=spot_names)
    if aligned_meta is None:
        return None
    features = aligned_meta.loc[:, coord_cols].to_numpy(dtype=np.float32)
    return _build_highlight_space_payload(features, keep_idx, knn_k=int(knn_k))


def build_highlight_ranking_spaces(
    *,
    embedding_source: str,
    embedding_tsv: Optional[str],
    spot_meta_tsv: Optional[str],
    patho_img: Optional[str],
    spot_names: Sequence[str],
    knn_k: int = 15,
) -> Dict[str, object]:
    spaces: Dict[str, object] = {}

    emb_space = load_highlight_embedding_space(
        embedding_source=embedding_source,
        embedding_tsv=embedding_tsv,
        spot_meta_tsv=spot_meta_tsv,
        patho_img=patho_img,
        spot_names=spot_names,
        knn_k=int(knn_k),
    )
    if emb_space is not None:
        spaces["embed"] = emb_space
    xy_space = load_highlight_xy_space(
        spot_meta_tsv=spot_meta_tsv,
        spot_names=spot_names,
        knn_k=int(knn_k),
    )
    if xy_space is not None:
        spaces["xy"] = xy_space
    return spaces


def score_selected_variants_for_highlight(
    *,
    variant_ids: Sequence[str],
    ad: np.ndarray,
    dp: np.ndarray,
    spaces: Mapping[str, object],
    variant_groups: Optional[Sequence[str]] = None,
    selection_scores: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    ad_arr = np.asarray(ad, dtype=np.float64)
    dp_arr = np.asarray(dp, dtype=np.float64)
    if ad_arr.shape != dp_arr.shape:
        raise ValueError(f"Highlight ranking AD/DP shapes differ: {ad_arr.shape} vs {dp_arr.shape}")
    if ad_arr.ndim != 2:
        raise ValueError(f"Highlight ranking expects 2D AD/DP matrices, got shape={ad_arr.shape}")
    if int(ad_arr.shape[0]) != int(len(variant_ids)):
        raise ValueError("variant_ids length does not match AD/DP rows for highlight ranking.")
    group_values = (
        [str(x) for x in variant_groups]
        if variant_groups is not None
        else ["variant" for _ in range(int(ad_arr.shape[0]))]
    )
    if len(group_values) != int(ad_arr.shape[0]):
        raise ValueError("variant_groups length does not match AD/DP rows for highlight ranking.")
    selection_values = (
        np.asarray(selection_scores, dtype=np.float64).reshape(-1)
        if selection_scores is not None
        else np.full((int(ad_arr.shape[0]),), np.nan, dtype=np.float64)
    )
    if selection_values.size != int(ad_arr.shape[0]):
        raise ValueError("selection_scores length does not match AD/DP rows for highlight ranking.")
    rows: List[Dict[str, object]] = []
    for idx, variant_id in enumerate(variant_ids):
        ad_row = ad_arr[idx, :]
        dp_row = dp_arr[idx, :]
        wt_row = np.maximum(dp_row - ad_row, 0.0)
        raw_vaf = np.divide(
            ad_row,
            dp_row,
            out=np.full(dp_row.shape, np.nan, dtype=np.float64),
            where=dp_row > 0.0,
        )
        row: Dict[str, object] = {
            "variant": str(variant_id),
            "variant_group": str(group_values[idx]),
            "selection_score": float(selection_values[idx]) if np.isfinite(selection_values[idx]) else np.nan,
            "sum_alt": float(ad_row.sum()),
            "sum_wt": float(wt_row.sum()),
            "sum_depth": float(dp_row.sum()),
            "n_observed_spots": int(np.sum(dp_row > 0.0)),
        }
        for space_name in ("embed", "xy"):
            score = np.nan
            lcb95 = np.nan
            if space_name in spaces:
                space_value = spaces[space_name]
                if isinstance(space_value, Mapping):
                    neighbors = np.asarray(space_value.get("neighbors"), dtype=np.int32)
                    spot_indices = np.asarray(space_value.get("spot_indices"), dtype=np.int32).reshape(-1)
                    if neighbors.ndim != 2:
                        raise ValueError(
                            f"Highlight ranking space '{space_name}' neighbors must be 2D, got shape={neighbors.shape}"
                        )
                    if neighbors.shape[0] != spot_indices.size:
                        raise ValueError(
                            f"Highlight ranking space '{space_name}' has inconsistent shape: "
                            f"{neighbors.shape[0]} neighbor rows vs {spot_indices.size} spot indices"
                        )
                    if np.any(spot_indices < 0) or np.any(spot_indices >= dp_row.shape[0]):
                        raise ValueError(
                            f"Highlight ranking space '{space_name}' references spot indices outside the matrix range."
                        )
                    vaf_space = raw_vaf[spot_indices]
                    dp_space = dp_row[spot_indices]
                else:
                    neighbors = np.asarray(space_value, dtype=np.int32)
                    vaf_space = raw_vaf
                    dp_space = dp_row
                score, lcb95 = compute_moran_like_lcb95(
                    vaf=vaf_space,
                    dp=dp_space,
                    neighbors=neighbors,
                    spot_weights=dp_space,
                )
            row[f"{space_name}_moran_like"] = float(score) if np.isfinite(score) else np.nan
            row[f"{space_name}_moran_like_lcb95"] = float(lcb95) if np.isfinite(lcb95) else np.nan
        rows.append(row)
    rank_df = pd.DataFrame(rows)
    scaled_cols: List[str] = []
    for space_name in ("embed", "xy"):
        lcb_col = f"{space_name}_moran_like_lcb95"
        scaled_col = f"{space_name}_moran_like_scaled"
        if lcb_col not in rank_df.columns:
            continue
        scaled = rank_scale_scores(pd.to_numeric(rank_df[lcb_col], errors="coerce").to_numpy(dtype=np.float64))
        rank_df[scaled_col] = scaled
        scaled_cols.append(scaled_col)
    highlight_scores: List[float] = []
    for row in rank_df.itertuples(index=False):
        finite_vals = [
            float(getattr(row, col))
            for col in scaled_cols
            if np.isfinite(float(getattr(row, col)))
        ]
        highlight_scores.append(float(max(finite_vals)) if finite_vals else np.nan)
    rank_df["highlight_score"] = np.asarray(highlight_scores, dtype=np.float64)

    for col in ["selection_score", "sum_alt", "sum_wt", "sum_depth"]:
        if col in rank_df.columns:
            rank_df[col] = pd.to_numeric(rank_df[col], errors="coerce")
    sort_cols: List[str] = ["highlight_score"]
    ascending: List[bool] = [False]
    if "embed_moran_like_lcb95" in rank_df.columns:
        sort_cols.append("embed_moran_like_lcb95")
        ascending.append(False)
    if "xy_moran_like_lcb95" in rank_df.columns:
        sort_cols.append("xy_moran_like_lcb95")
        ascending.append(False)
    sort_cols.extend(["selection_score", "sum_depth", "variant"])
    ascending.extend([False, False, True])
    return rank_df.sort_values(sort_cols, ascending=ascending, na_position="last").reset_index(drop=True)


def _mitoembed_shrink_af(ad: np.ndarray, dp: np.ndarray) -> np.ndarray:
    return np.where(dp > 0.0, (ad + 0.5) / (dp + 1.0), 0.0).astype(np.float32)


def _mitoembed_extract_position(variant: str) -> str:
    parts = [p for p in re.split(r"[:_>]", str(variant)) if p != ""]
    if len(parts) >= 2:
        return str(parts[1])
    return str(variant)


def _mitoembed_weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0.0)
    if int(mask.sum()) == 0:
        return np.zeros((len(list(probs)),), dtype=np.float64)
    x = x[mask]
    w = w[mask]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cw = np.cumsum(w)
    total = float(cw[-1])
    out: list[float] = []
    for p in probs:
        target = float(np.clip(float(p), 0.0, 1.0)) * total
        idx = int(np.searchsorted(cw, target, side="left"))
        idx = min(max(idx, 0), x.shape[0] - 1)
        out.append(float(x[idx]))
    return np.asarray(out, dtype=np.float64)


def _mitoembed_best_split_gain(values: np.ndarray, weights: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0.0)
    if int(mask.sum()) < 3:
        return 0.0
    x = x[mask]
    w = w[mask]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cw = np.cumsum(w)
    cs = np.cumsum(w * x)
    total_w = float(cw[-1])
    total_s = float(cs[-1])
    if total_w <= 0.0:
        return 0.0
    best = 0.0
    for i in range(0, x.shape[0] - 1):
        left_w = float(cw[i])
        right_w = float(total_w - left_w)
        if left_w <= 0.0 or right_w <= 0.0:
            continue
        left_mean = float(cs[i] / left_w)
        right_mean = float((total_s - cs[i]) / right_w)
        gain = (left_w / total_w) * (right_w / total_w) * (left_mean - right_mean) ** 2
        if gain > best:
            best = gain
    return float(best)


def _vafrank_split_distance(values: np.ndarray) -> Tuple[float, int, int, float, float]:
    """Maximize D = sqrt(min(n_left, n_right)) * delta_VAF**2 on eligible splits."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < defaults.VAFRANK_MIN_QUALIFIED_SPOTS:
        return 0.0, 0, 0, 0.0, 0.0
    x = np.sort(x)
    cs = np.cumsum(x)
    total = float(cs[-1])
    best = 0.0
    best_left = 0
    best_right = 0
    best_left_mean = 0.0
    best_right_mean = 0.0
    for idx in range(defaults.VAFRANK_MIN_SPLIT_SPOTS - 1, x.size - defaults.VAFRANK_MIN_SPLIT_SPOTS):
        n_left = int(idx + 1)
        n_right = int(x.size - n_left)
        left_mean = float(cs[idx] / n_left)
        right_mean = float((total - cs[idx]) / n_right)
        distance = math.sqrt(float(min(n_left, n_right))) * (right_mean - left_mean) ** 2
        if distance > best:
            best = float(distance)
            best_left = n_left
            best_right = n_right
            best_left_mean = left_mean
            best_right_mean = right_mean
    return best, best_left, best_right, best_left_mean, best_right_mean


def _mitoembed_pearson_overdispersion(ad: np.ndarray, dp: np.ndarray, p_bulk: np.ndarray) -> np.ndarray:
    mu = dp * p_bulk[:, None]
    var = dp * p_bulk[:, None] * (1.0 - p_bulk[:, None])
    mask = dp > 0.0
    z = np.where(mask, (ad - mu) ** 2 / np.clip(var, 1e-8, None), 0.0)
    dof = np.maximum(mask.sum(axis=1) - 1, 1)
    return (z.sum(axis=1) / dof).astype(np.float64)


def _mitoembed_binomial_deviance(ad: np.ndarray, dp: np.ndarray, p_bulk: np.ndarray) -> np.ndarray:
    ref = np.clip(dp - ad, 0.0, None)
    mu_alt = np.clip(dp * p_bulk[:, None], 1e-8, None)
    mu_ref = np.clip(dp * (1.0 - p_bulk[:, None]), 1e-8, None)
    term_alt = np.where(ad > 0.0, ad * np.log(np.clip(ad, 1e-8, None) / mu_alt), 0.0)
    term_ref = np.where(ref > 0.0, ref * np.log(np.clip(ref, 1e-8, None) / mu_ref), 0.0)
    return (2.0 * (term_alt + term_ref).sum(axis=1)).astype(np.float64)


_VAFRANK_WORKER_AF: Optional[np.ndarray] = None
_VAFRANK_WORKER_DP: Optional[np.ndarray] = None
_VAFRANK_WORKER_SUM_ALT: Optional[np.ndarray] = None
_VAFRANK_WORKER_SUM_WT: Optional[np.ndarray] = None
_VAFRANK_WORKER_SCORE_MASK: Optional[np.ndarray] = None


def _vafrank_split_distance_batch(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < defaults.VAFRANK_MIN_QUALIFIED_SPOTS:
        return np.zeros((x.shape[0] if x.ndim == 2 else 0,), dtype=np.float64)
    x = np.sort(x, axis=1)
    cs = np.cumsum(x, axis=1, dtype=np.float64)
    total = cs[:, -1][:, None]
    n = x.shape[1]
    left_n = np.arange(1, n, dtype=np.float64)
    right_n = (n - left_n).astype(np.float64)
    left_mean = cs[:, :-1] / left_n[None, :]
    right_mean = (total - cs[:, :-1]) / right_n[None, :]
    scale = np.sqrt(np.minimum(left_n, right_n))[None, :]
    distances = scale * np.square(right_mean - left_mean)
    eligible = (left_n >= defaults.VAFRANK_MIN_SPLIT_SPOTS) & (right_n >= defaults.VAFRANK_MIN_SPLIT_SPOTS)
    return np.max(distances[:, eligible], axis=1).astype(np.float64, copy=False)


def _vafrank_permute_alt_counts_batch(
    dp: np.ndarray,
    alt_reads: int,
    n_sim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    population = np.rint(np.asarray(dp, dtype=np.float64)).astype(np.int64)
    total = int(population.sum())
    draws = int(min(max(int(alt_reads), 0), total))
    if int(n_sim) <= 0 or population.size == 0:
        return np.zeros((0, population.size), dtype=np.float64)
    if total <= 0 or draws <= 0:
        return np.zeros((int(n_sim), population.size), dtype=np.float64)
    return rng.multivariate_hypergeometric(population, draws, size=int(n_sim)).astype(np.float64, copy=False)


def _vafrank_score_null_rows(
    *,
    start: int,
    end: int,
    af: np.ndarray,
    dp: np.ndarray,
    sum_alt: np.ndarray,
    sum_wt: np.ndarray,
    score_mask: Optional[np.ndarray] = None,
    n_sim_eff: int,
    seed: int,
) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start = int(start)
    end = int(end)
    n = max(end - start, 0)
    distance = np.zeros((n,), dtype=np.float64)
    null_mean = np.zeros((n,), dtype=np.float64)
    null_sd = np.zeros((n,), dtype=np.float64)
    zscore = np.zeros((n,), dtype=np.float64)
    score = np.zeros((n,), dtype=np.float64)
    best_left = np.zeros((n,), dtype=np.int64)
    best_right = np.zeros((n,), dtype=np.int64)
    best_left_mean = np.zeros((n,), dtype=np.float64)
    best_right_mean = np.zeros((n,), dtype=np.float64)

    for out_i, row_i in enumerate(range(start, end)):
        if score_mask is not None and not bool(score_mask[row_i]):
            continue
        covered = np.asarray(dp[row_i] >= defaults.VAFRANK_MIN_SPOT_DP, dtype=bool)
        if int(covered.sum()) < defaults.VAFRANK_MIN_QUALIFIED_SPOTS:
            continue
        dist, n_left, n_right, left_mean, right_mean = _vafrank_split_distance(af[row_i, covered])
        distance[out_i] = dist
        best_left[out_i] = n_left
        best_right[out_i] = n_right
        best_left_mean[out_i] = left_mean
        best_right_mean[out_i] = right_mean
        if (
            int(n_sim_eff) > 0
            and int(np.sum(covered)) >= defaults.VAFRANK_MIN_QUALIFIED_SPOTS
            and float(sum_alt[row_i]) > 0.0
            and float(sum_wt[row_i]) > 0.0
        ):
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(row_i) & 0xFFFFFFFF])
            )
            alt_reads = int(round(float(sum_alt[row_i])))
            dp_cov = dp[row_i, covered]
            sim_ad = _vafrank_permute_alt_counts_batch(dp_cov, alt_reads, int(n_sim_eff), rng)
            sim_af = _mitoembed_shrink_af(sim_ad, dp_cov[None, :])
            null_values = _vafrank_split_distance_batch(sim_af)
            null_mean[out_i] = float(np.mean(null_values))
            null_sd[out_i] = float(np.std(null_values, ddof=1)) if int(n_sim_eff) > 1 else 0.0
        if null_sd[out_i] > 0.0 and np.isfinite(null_sd[out_i]):
            zscore[out_i] = (distance[out_i] - null_mean[out_i]) / null_sd[out_i]
        else:
            zscore[out_i] = float("inf") if distance[out_i] > null_mean[out_i] else 0.0
        # Keep D for the split and permutation Z; rank by effect size times Z.
        delta_vaf = right_mean - left_mean
        score[out_i] = zscore[out_i] * delta_vaf if np.isfinite(zscore[out_i]) else delta_vaf
    return (
        start,
        end,
        distance,
        null_mean,
        null_sd,
        zscore,
        score,
        best_left,
        best_right,
        best_left_mean,
        best_right_mean,
    )


def _vafrank_score_null_chunk(
    task: Tuple[int, int, int, int],
) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if (
        _VAFRANK_WORKER_AF is None
        or _VAFRANK_WORKER_DP is None
        or _VAFRANK_WORKER_SUM_ALT is None
        or _VAFRANK_WORKER_SUM_WT is None
    ):
        raise RuntimeError("vafrank worker context is not initialized.")
    start, end, n_sim_eff, seed = task
    return _vafrank_score_null_rows(
        start=int(start),
        end=int(end),
        af=_VAFRANK_WORKER_AF,
        dp=_VAFRANK_WORKER_DP,
        sum_alt=_VAFRANK_WORKER_SUM_ALT,
        sum_wt=_VAFRANK_WORKER_SUM_WT,
        score_mask=_VAFRANK_WORKER_SCORE_MASK,
        n_sim_eff=int(n_sim_eff),
        seed=int(seed),
    )


def _mitoembed_score_variants(
    *,
    variants: Sequence[str],
    ad: np.ndarray,
    dp: np.ndarray,
    af: np.ndarray,
    score_mode: str,
    min_mean_dp: float,
    min_covered_frac: float,
    carrier_min_af: float,
    carrier_min_ad: float,
    drop_duplicate_positions: bool = True,
    min_total_dp: float = defaults.VAFRANK_MIN_TOTAL_DP,
    min_sum_alt: float = defaults.VAFRANK_MIN_SUM_ALT,
    min_sum_wt: float = defaults.VAFRANK_MIN_SUM_WT,
    summary_ratio_min: float = defaults.VAFRANK_MIN_SUMMARY_VAF,
    n_sim: int = 200,
    seed: int = 1,
    jobs: int = 1,
    score_tsv: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    mean_dp = dp.mean(axis=1)
    sum_alt = np.asarray(ad.sum(axis=1), dtype=np.float64)
    sum_depth = np.asarray(dp.sum(axis=1), dtype=np.float64)
    sum_wt = np.asarray(np.maximum(sum_depth - sum_alt, 0.0), dtype=np.float64)
    covered_frac = (dp >= 2.0).mean(axis=1)
    summary_ratio = np.divide(sum_alt, sum_depth, out=np.zeros_like(sum_alt), where=sum_depth > 0.0)
    score_mask = (
        np.isfinite(sum_depth)
        & np.isfinite(sum_alt)
        & np.isfinite(sum_wt)
        & np.isfinite(summary_ratio)
        & (sum_depth >= float(min_total_dp))
        & (covered_frac >= float(min_covered_frac))
        & (sum_alt > float(min_sum_alt))
        & (sum_wt > float(min_sum_wt))
        & (summary_ratio >= float(summary_ratio_min))
    )
    qualified = dp >= defaults.VAFRANK_MIN_SPOT_DP
    score_mask &= qualified.sum(axis=1) >= defaults.VAFRANK_MIN_QUALIFIED_SPOTS
    # The null population and ALT/WT totals must use the same qualified cells.
    null_sum_alt = np.asarray(np.where(qualified, ad, 0.0).sum(axis=1), dtype=np.float64)
    null_sum_wt = np.asarray(np.where(qualified, dp - ad, 0.0).sum(axis=1), dtype=np.float64)
    carrier_frac = ((ad >= float(carrier_min_ad)) & (af >= float(carrier_min_af))).mean(axis=1)
    conf = np.where(dp > 0.0, dp / (dp + 10.0), 0.0)
    conf_sum = np.maximum(conf.sum(axis=1), 1e-6)
    mu = np.sum(af * conf, axis=1) / conf_sum
    weighted_variance = np.sum(conf * (af - mu[:, None]) ** 2, axis=1) / conf_sum
    balance = np.sqrt(np.clip(carrier_frac * (1.0 - carrier_frac), 1e-8, 0.25)) / 0.5
    weighted_entropy = -(mu * np.log(np.clip(mu, 1e-8, 1.0)) + (1.0 - mu) * np.log(np.clip(1.0 - mu, 1e-8, 1.0)))
    weighted_mad = np.sum(conf * np.abs(af - mu[:, None]), axis=1) / conf_sum
    log_depth = np.log1p(np.maximum(mean_dp, 0.0))
    gap_90_10 = np.zeros((af.shape[0],), dtype=np.float64)
    iqr = np.zeros((af.shape[0],), dtype=np.float64)
    vafrank_distance = np.zeros((af.shape[0],), dtype=np.float64)
    vafrank_null_mean = np.zeros((af.shape[0],), dtype=np.float64)
    vafrank_null_sd = np.zeros((af.shape[0],), dtype=np.float64)
    vafrank_zscore = np.zeros((af.shape[0],), dtype=np.float64)
    vafrank_score = np.zeros((af.shape[0],), dtype=np.float64)
    best_split_n_left = np.zeros((af.shape[0],), dtype=np.int64)
    best_split_n_right = np.zeros((af.shape[0],), dtype=np.int64)
    best_split_mean_af_left = np.zeros((af.shape[0],), dtype=np.float64)
    best_split_mean_af_right = np.zeros((af.shape[0],), dtype=np.float64)
    n_sim_eff = max(0, int(n_sim))
    worker_count = max(1, int(jobs))

    score_header = [
        "variant",
        "position",
        "vafrank_score",
        "vafrank_zscore",
        "vafrank_distance",
        "vafrank_null_mean",
        "vafrank_null_sd",
        "best_split_n_left",
        "best_split_n_right",
        "best_split_n_min",
        "best_split_mean_af_left",
        "best_split_mean_af_right",
        "sum_alt",
        "sum_wt",
        "sum_depth",
        "total_dp",
        "summary_ratio",
        "mean_dp",
        "covered_frac_dp2",
        "carrier_frac",
        "pass_filter",
    ]
    score_path = None
    score_handle = None
    score_writer = None
    if score_tsv:
        score_path = Path(score_tsv)
        score_path.parent.mkdir(parents=True, exist_ok=True)
        score_handle = open(score_path, "w", newline="")
        score_writer = csv.writer(score_handle, delimiter="\t", lineterminator="\n")
        score_writer.writerow(score_header)
    def assign_result(
        result: Tuple[
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ) -> None:
        (
            start,
            end,
            distance,
            null_mean,
            null_sd,
            zscore,
            score_values,
            n_left,
            n_right,
            left_mean,
            right_mean,
        ) = result
        sl = slice(int(start), int(end))
        vafrank_distance[sl] = distance
        vafrank_null_mean[sl] = null_mean
        vafrank_null_sd[sl] = null_sd
        vafrank_zscore[sl] = zscore
        vafrank_score[sl] = score_values
        best_split_n_left[sl] = n_left
        best_split_n_right[sl] = n_right
        best_split_mean_af_left[sl] = left_mean
        best_split_mean_af_right[sl] = right_mean
        if score_writer is not None and score_handle is not None:
            for row_i in range(int(start), int(end)):
                if not bool(score_mask[row_i]):
                    continue
                best_min = min(int(best_split_n_left[row_i]), int(best_split_n_right[row_i]))
                row_pass = bool(
                    np.isfinite(float(vafrank_score[row_i]))
                    and float(vafrank_distance[row_i]) > 0.0
                )
                score_writer.writerow(
                    [
                        str(variants[row_i]),
                        _mitoembed_extract_position(str(variants[row_i])),
                        f"{vafrank_score[row_i]:.12g}",
                        f"{vafrank_zscore[row_i]:.12g}",
                        f"{vafrank_distance[row_i]:.12g}",
                        f"{vafrank_null_mean[row_i]:.12g}",
                        f"{vafrank_null_sd[row_i]:.12g}",
                        int(best_split_n_left[row_i]),
                        int(best_split_n_right[row_i]),
                        int(best_min),
                        f"{best_split_mean_af_left[row_i]:.12g}",
                        f"{best_split_mean_af_right[row_i]:.12g}",
                        f"{sum_alt[row_i]:.12g}",
                        f"{sum_wt[row_i]:.12g}",
                        f"{sum_depth[row_i]:.12g}",
                        f"{sum_depth[row_i]:.12g}",
                        f"{summary_ratio[row_i]:.12g}",
                        f"{mean_dp[row_i]:.12g}",
                        f"{covered_frac[row_i]:.12g}",
                        f"{carrier_frac[row_i]:.12g}",
                        int(row_pass),
                    ]
                )
            score_handle.flush()
    parallel_attempted = False
    parallel_done = False
    if (
        worker_count > 1
        and n_sim_eff > 0
        and int(af.shape[0]) >= max(worker_count * 4, 64)
        and sys.platform != "win32"
    ):
        parallel_attempted = True
        chunk_size = max(1, int(math.ceil(float(af.shape[0]) / float(worker_count * 8))))
        tasks = [
            (start, min(start + chunk_size, int(af.shape[0])), int(n_sim_eff), int(seed))
            for start in range(0, int(af.shape[0]), chunk_size)
        ]
        global _VAFRANK_WORKER_AF, _VAFRANK_WORKER_DP, _VAFRANK_WORKER_SUM_ALT, _VAFRANK_WORKER_SUM_WT
        global _VAFRANK_WORKER_SCORE_MASK
        _VAFRANK_WORKER_AF = np.asarray(af, dtype=np.float32)
        _VAFRANK_WORKER_DP = np.asarray(dp, dtype=np.float32)
        _VAFRANK_WORKER_SUM_ALT = null_sum_alt
        _VAFRANK_WORKER_SUM_WT = null_sum_wt
        _VAFRANK_WORKER_SCORE_MASK = np.asarray(score_mask, dtype=bool)
        try:
            ctx = get_context("fork")
            with ctx.Pool(processes=worker_count) as pool:
                for result in pool.imap_unordered(_vafrank_score_null_chunk, tasks, chunksize=1):
                    assign_result(result)
            parallel_done = True
        except Exception as exc:
            print(f"[WARN] vafrank parallel scoring failed; falling back to serial scoring: {exc}", file=sys.stderr)
        finally:
            _VAFRANK_WORKER_AF = None
            _VAFRANK_WORKER_DP = None
            _VAFRANK_WORKER_SUM_ALT = None
            _VAFRANK_WORKER_SUM_WT = None
            _VAFRANK_WORKER_SCORE_MASK = None
    if not parallel_done:
        if parallel_attempted and score_path is not None:
            if score_handle is not None:
                score_handle.close()
            score_handle = open(score_path, "w", newline="")
            score_writer = csv.writer(score_handle, delimiter="\t", lineterminator="\n")
            score_writer.writerow(score_header)
        assign_result(
            _vafrank_score_null_rows(
                start=0,
                end=int(af.shape[0]),
                af=np.asarray(af, dtype=np.float32),
                dp=np.asarray(dp, dtype=np.float32),
                sum_alt=null_sum_alt,
                sum_wt=null_sum_wt,
                score_mask=np.asarray(score_mask, dtype=bool),
                n_sim_eff=int(n_sim_eff),
                seed=int(seed),
            )
        )
    if score_handle is not None:
        score_handle.close()
    split_gain = vafrank_distance
    score_mode_text = str(score_mode).strip().lower()
    legacy_modes = {
        "split_bal",
        "mt_sharednull_dev",
        "mt_sharednull_od",
        "var_bal",
        "entropy_bal",
        "mad_bal",
        "qgap_bal",
        "iqr_bal",
        "split_depth",
        "carrier_bal",
    }
    if score_mode_text in legacy_modes:
        for i in range(af.shape[0]):
            q10, q25, q75, q90 = _mitoembed_weighted_quantile(af[i], conf[i], [0.10, 0.25, 0.75, 0.90]).tolist()
            gap_90_10[i] = max(0.0, float(q90 - q10))
            iqr[i] = max(0.0, float(q75 - q25))
            split_gain[i] = _mitoembed_best_split_gain(af[i], conf[i])
        p_bulk = np.clip((sum_alt + 0.5) / (sum_depth + 1.0), 1e-6, 1.0 - 1e-6)
        pb_log_od = np.log1p(np.maximum(_mitoembed_pearson_overdispersion(ad, dp, p_bulk), 0.0))
        pb_log_dev = np.log1p(np.maximum(_mitoembed_binomial_deviance(ad, dp, p_bulk), 0.0))
    if score_mode_text in {"vafrank", "vafrank_score", "mt_sharednull_z", "mt_sharednull_addz"}:
        score = vafrank_score
    elif score_mode_text == "split_bal":
        score = split_gain * balance * log_depth
    elif score_mode_text == "mt_sharednull_dev":
        score = split_gain * balance * log_depth * pb_log_dev
    elif score_mode_text == "mt_sharednull_od":
        score = split_gain * balance * log_depth * pb_log_od
    elif score_mode_text == "var_bal":
        score = weighted_variance * balance * log_depth
    elif score_mode_text == "entropy_bal":
        score = weighted_entropy * balance * log_depth
    elif score_mode_text == "mad_bal":
        score = weighted_mad * balance * log_depth
    elif score_mode_text == "qgap_bal":
        score = gap_90_10 * balance * log_depth
    elif score_mode_text == "iqr_bal":
        score = iqr * balance * log_depth
    elif score_mode_text == "split_depth":
        score = split_gain * log_depth
    elif score_mode_text == "carrier_bal":
        score = balance * log_depth
    else:
        raise ValueError(f"Unsupported variant score mode: {score_mode}")
    rank_df = pd.DataFrame(
        {
            "variant": list(variants),
            "position": [_mitoembed_extract_position(v) for v in variants],
            "score": np.asarray(score, dtype=np.float64),
            "vafrank_score": np.asarray(vafrank_score, dtype=np.float64),
            "vafrank_zscore": np.asarray(vafrank_zscore, dtype=np.float64),
            "vafrank_distance": np.asarray(vafrank_distance, dtype=np.float64),
            "vafrank_null_mean": np.asarray(vafrank_null_mean, dtype=np.float64),
            "vafrank_null_sd": np.asarray(vafrank_null_sd, dtype=np.float64),
            "best_split_n_left": best_split_n_left,
            "best_split_n_right": best_split_n_right,
            "best_split_n_min": np.minimum(best_split_n_left, best_split_n_right),
            "best_split_mean_af_left": np.asarray(best_split_mean_af_left, dtype=np.float64),
            "best_split_mean_af_right": np.asarray(best_split_mean_af_right, dtype=np.float64),
            "sum_alt": sum_alt,
            "sum_wt": sum_wt,
            "sum_depth": sum_depth,
            "total_dp": sum_depth,
            "summary_ratio": summary_ratio,
            "mean_dp": np.asarray(mean_dp, dtype=np.float64),
            "covered_frac_dp2": np.asarray(covered_frac, dtype=np.float64),
            "carrier_frac": np.asarray(carrier_frac, dtype=np.float64),
            "weighted_variance": np.asarray(weighted_variance, dtype=np.float64),
            "weighted_entropy": np.asarray(weighted_entropy, dtype=np.float64),
            "weighted_mad": np.asarray(weighted_mad, dtype=np.float64),
            "gap_90_10": np.asarray(gap_90_10, dtype=np.float64),
            "iqr": np.asarray(iqr, dtype=np.float64),
            "split_gain": np.asarray(split_gain, dtype=np.float64),
            "pass_filter": (
                np.isfinite(np.asarray(score, dtype=np.float64))
                & (np.asarray(sum_depth, dtype=np.float64) >= float(min_total_dp))
                & (np.asarray(covered_frac, dtype=np.float64) >= float(min_covered_frac))
                & (np.asarray(sum_alt, dtype=np.float64) > float(min_sum_alt))
                & (np.asarray(sum_wt, dtype=np.float64) > float(min_sum_wt))
                & (np.asarray(summary_ratio, dtype=np.float64) >= float(summary_ratio_min))
                & (np.asarray(vafrank_distance, dtype=np.float64) > 0.0)
            ),
        }
    )
    work = rank_df.loc[rank_df["pass_filter"]].copy()
    work = work.sort_values(
        ["score"],
        ascending=[False],
        kind="mergesort",
    ).reset_index(drop=True)
    if bool(drop_duplicate_positions):
        work = work.drop_duplicates(subset=["position"], keep="first").reset_index(drop=True)
    work.insert(0, "rank", np.arange(1, work.shape[0] + 1, dtype=int))
    return work


def _mitoembed_build_centered_af_representation(
    *,
    ad: np.ndarray,
    dp: np.ndarray,
    af: np.ndarray,
    mean_dp: np.ndarray,
    top_idx: np.ndarray,
    top_scores: Optional[np.ndarray] = None,
    tree_variant_weight: str = "none",
) -> np.ndarray:
    idx = np.asarray(top_idx, dtype=int)
    conf = np.where(dp[idx] > 0.0, np.sqrt(dp[idx] / (dp[idx] + 10.0)), 0.0)
    centered = af[idx] - af[idx].mean(axis=1, keepdims=True)
    variant_weight = np.sqrt(np.log1p(np.maximum(mean_dp[idx], 1.0)))[:, None]
    x = centered * conf * variant_weight
    mode = str(tree_variant_weight).strip().lower()
    if mode == "score_norm":
        if top_scores is None:
            raise ValueError("top_scores is required when tree_variant_weight='score_norm'.")
        raw_scores = np.asarray(top_scores, dtype=np.float64).reshape(-1)
        if raw_scores.size != idx.size:
            raise ValueError(f"top_scores length {raw_scores.size} does not match selected variants {idx.size}")
        raw_scores = np.where(np.isfinite(raw_scores) & (raw_scores > 0.0), raw_scores, 0.0)
        total = float(raw_scores.sum())
        if total > 0.0:
            x = x * np.sqrt(raw_scores / total).astype(np.float64)[:, None]
    elif mode != "none":
        raise ValueError(f"Unsupported tree variant weighting mode: {tree_variant_weight}")
    return np.nan_to_num(x.T, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def compute_moran_like_lcb95(
    vaf: np.ndarray,
    dp: np.ndarray,
    neighbors: np.ndarray,
    *,
    spot_weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    nan_result = (float("nan"), float("nan"))
    vaf_arr = np.asarray(vaf, dtype=np.float64).reshape(-1)
    dp_arr = np.asarray(dp, dtype=np.float64).reshape(-1)
    observed = dp_arr > 0.0
    idx = np.where(observed)[0]
    if idx.size < 3:
        return nan_result
    if spot_weights is None:
        raw_w = np.ones((idx.size,), dtype=np.float64)
    else:
        raw_w = np.asarray(spot_weights, dtype=np.float64).reshape(-1)[idx]
        raw_w = np.where(np.isfinite(raw_w) & (raw_w > 0.0), raw_w, 0.0)
        if float(raw_w.sum()) <= 0.0:
            return nan_result
    norm_w = raw_w / float(raw_w.sum())
    values = vaf_arr[idx]
    mu = float(np.average(values, weights=norm_w))
    centered_obs = values - mu
    denom = float(np.sum(norm_w * np.square(centered_obs)))
    if not np.isfinite(denom) or denom <= 1e-12:
        return nan_result
    pos_lookup = {int(global_i): int(local_i) for local_i, global_i in enumerate(idx.tolist())}
    local_terms = np.zeros((idx.size,), dtype=np.float64)
    for local_i, global_i in enumerate(idx.tolist()):
        nbr = neighbors[int(global_i)]
        if nbr.size == 0:
            continue
        valid = nbr[observed[nbr]]
        if valid.size == 0:
            continue
        nbr_local = np.asarray([pos_lookup[int(j)] for j in valid.tolist()], dtype=np.int64)
        lag = float(np.mean(centered_obs[nbr_local]))
        local_terms[local_i] = float(norm_w[local_i] * centered_obs[local_i] * lag / denom)
    score = float(np.clip(float(np.sum(local_terms)), -1.0, 1.0))
    if local_terms.size <= 1:
        return score, score
    mu_local = float(np.average(local_terms, weights=norm_w))
    var_local = float(np.average(np.square(local_terms - mu_local), weights=norm_w))
    n_eff = float(1.0 / np.sum(np.square(norm_w)))
    se = float(math.sqrt(max(var_local, 0.0) / max(n_eff, 1.0)))
    lcb95 = float(np.clip(score - 1.96 * se, -1.0, 1.0))
    return float(score), float(lcb95)
