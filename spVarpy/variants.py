from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _parse_mn(entry: str) -> Tuple[int, int]:
    """Parse 'm/n' -> (m, n)."""
    left, _, right = str(entry).partition("/")
    if left == "" or right == "":
        raise ValueError("not m/n")
    return int(left), int(right)


def load_mn_tsv_as_counts(
    filepath: str,
    *,
    spot_order: Optional[Sequence[str]] = None,
    spot_name_transform: Optional[Callable[[str], str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Load a variant-by-spot m/n matrix as ALT and depth read counts."""
    df = pd.read_csv(filepath, sep="\t", dtype=str).fillna("")
    variant_ids = df.iloc[:, 0].astype(str).tolist()
    data = df.iloc[:, 1:]

    spot_names = list(data.columns)
    if spot_order is not None:
        order = list(spot_order)
        if spot_name_transform is not None:
            order = [spot_name_transform(s) for s in order]
        available = {
            (spot_name_transform(s) if spot_name_transform is not None else s): s
            for s in spot_names
        }
        valid = [available[s] for s in order if s in available]
        missing = [s for s in order if s not in available]
        if missing:
            print(f"[phyloembed] Warning: {len(missing)} spots in spot_order not found in {filepath}.")
        if not valid:
            raise ValueError("No spots from spot_order were found in the variant file.")
        data = data[valid]
        spot_names = valid
    arr = data.to_numpy(dtype=object)
    alt = np.zeros(arr.shape, dtype=np.float32)
    depth = np.zeros(arr.shape, dtype=np.float32)

    mask = arr != ""
    rows, cols = np.where(mask)
    for r, c in zip(rows.tolist(), cols.tolist()):
        try:
            m, n = _parse_mn(arr[r, c])
            if n > 0:
                alt[r, c] = min(float(m), float(n))
                depth[r, c] = float(n)
        except Exception:
            # malformed treated as 0
            continue
    return alt, depth, variant_ids, spot_names


@dataclass
class VariantMatrix:
    """Variant read-count matrix (variants x spots) + ids."""

    Y: np.ndarray  # ALT counts or binary fallback, shape (V, N)
    variant_ids: List[str]
    depth: Optional[np.ndarray] = None  # depth counts, same shape as Y

    def __post_init__(self) -> None:
        self.Y = np.asarray(self.Y, dtype=np.float32)
        if self.Y.ndim != 2:
            raise ValueError("VariantMatrix.Y must be a 2D matrix.")
        if self.depth is not None:
            self.depth = np.asarray(self.depth, dtype=np.float32)
            if self.depth.shape != self.Y.shape:
                raise ValueError("VariantMatrix.depth must have the same shape as Y.")
        if len(self.variant_ids) != self.Y.shape[0]:
            raise ValueError("variant_ids length must match the number of variant rows.")

    @property
    def n_variants(self) -> int:
        return int(self.Y.shape[0])

    @property
    def n_spots(self) -> int:
        return int(self.Y.shape[1])

    def wt_counts(self) -> np.ndarray:
        if self.depth is None:
            return np.maximum(1.0 - (np.asarray(self.Y, dtype=np.float32) > 0).astype(np.float32), 0.0)
        return np.maximum(np.asarray(self.depth, dtype=np.float32) - np.asarray(self.Y, dtype=np.float32), 0.0)


@dataclass
class BootstrapConfig:
    """Threshold for reporting active variants with fixed weights."""

    drop_threshold: float = 0.02


class VariantBootstrapper:
    """Hold fixed per-variant weights and their activity summary."""

    def __init__(
        self,
        variants: VariantMatrix,
        *,
        config: BootstrapConfig,
        initial_weights: Optional[Sequence[float]] = None,
    ):
        self.variants = variants

        if initial_weights is None:
            self.weights = np.ones((variants.n_variants,), dtype=np.float32)
        else:
            weights = np.asarray(initial_weights, dtype=np.float32).reshape(-1)
            if weights.shape[0] != variants.n_variants:
                raise ValueError("initial_weights length must match the number of variants.")
            weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
            weights = np.maximum(weights, 0.0).astype(np.float32, copy=False)
            if float(weights.sum()) <= 1e-12:
                weights = np.ones((variants.n_variants,), dtype=np.float32)
            self.weights = weights
        # Activity is reported in the summary; training uses the fixed weights.
        self.active = self.weights > float(config.drop_threshold)
        if not bool(np.any(self.active)):
            self.active = np.ones_like(self.weights, dtype=bool)

    def summary(self) -> dict:
        return {
            "n_variants": self.variants.n_variants,
            "active": int(self.active.sum()),
            "mean_weight_active": float(self.weights[self.active].mean()) if self.active.any() else 0.0,
        }
