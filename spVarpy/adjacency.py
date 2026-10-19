from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def _as_int_array(x) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError("x/y must be 1D arrays")
    # Accept numeric strings (e.g. "5348.2755") and cast safely.
    try:
        arr_f = arr.astype(np.float64)
    except (TypeError, ValueError):
        bad = []
        for v in arr.tolist():
            try:
                float(v)
            except (TypeError, ValueError):
                bad.append(repr(v))
                if len(bad) >= 5:
                    break
        if bad:
            raise ValueError(
                "x/y must be numeric (int/float or numeric strings). "
                f"Bad value examples: {', '.join(bad)}"
            )
        arr_f = np.asarray([float(v) for v in arr], dtype=np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("x/y contains NaN or inf values.")
    return arr_f.astype(np.int32)


def _subsample_indices(n: int, max_n: int, seed: int = 0) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=max_n, replace=False))


def _pick_corner_annotation_indices(
    x: np.ndarray,
    y_plot: np.ndarray,
    width: int,
    height: int,
) -> list[tuple[int, tuple[float, float], str, str]]:
    corners = [
        ((0.0, 0.0), (12.0, 12.0), "left", "bottom"),
        ((float(max(width - 1, 0)), 0.0), (-12.0, 12.0), "right", "bottom"),
        ((0.0, float(max(height - 1, 0))), (12.0, -12.0), "left", "top"),
        (
            (float(max(width - 1, 0)), float(max(height - 1, 0))),
            (-12.0, -12.0),
            "right",
            "top",
        ),
    ]
    pts = np.column_stack([x.astype(np.float64), y_plot.astype(np.float64)])
    used: set[int] = set()
    picked: list[tuple[int, tuple[float, float], str, str]] = []
    for target, offset, ha, va in corners:
        delta = pts - np.asarray(target, dtype=np.float64)
        dist2 = np.sum(delta * delta, axis=1)
        order = np.argsort(dist2, kind="mergesort")
        chosen = None
        for idx in order.tolist():
            if idx not in used:
                chosen = int(idx)
                break
        if chosen is None:
            chosen = int(order[0])
        used.add(chosen)
        picked.append((chosen, offset, ha, va))
    return picked


def plot_image_pixel_alignment(
    image: np.ndarray,
    x_pixel,
    y_pixel,
    *,
    out_path: Optional[str] = None,
    show_plot: bool = False,
    compare_yflip: bool = False,
    max_points: int = 60000,
    seed: int = 0,
    point_size: float = 3.0,
    alpha: float = 0.85,
    title_prefix: str = "Image-Pixel Alignment",
    point_labels: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Visualize and optionally save image/pixel alignment diagnostics.

    This is intended as a sanity check for coordinate orientation before patch extraction.
    """
    if image is None:
        return None
    x = _as_int_array(x_pixel)
    y = _as_int_array(y_pixel)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x_pixel and y_pixel must have the same length")
    labels = None
    if point_labels is not None:
        labels = [str(v) for v in point_labels]
        if len(labels) != x.shape[0]:
            raise ValueError("point_labels must have the same length as x_pixel/y_pixel")
    if image.ndim < 2:
        raise ValueError("image must be HxW or HxWxC")
    idx = _subsample_indices(x.shape[0], int(max_points), seed=int(seed))
    xs = x[idx]
    ys = y[idx]

    h, w = image.shape[:2]

    import matplotlib.pyplot as plt

    ys_plot = (h - 1) - ys if compare_yflip else ys
    y_full_plot = (h - 1) - y if compare_yflip else y

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image)
    ax.scatter(xs, ys_plot, s=point_size, c="red", alpha=alpha, linewidths=0)
    if labels is not None and x.shape[0] > 0:
        marker_size = max(float(point_size) * 22.0, 90.0)
        for spot_idx, offset, ha, va in _pick_corner_annotation_indices(x, y_full_plot, w, h):
            spot_x = float(x[spot_idx])
            spot_y = float(y_full_plot[spot_idx])
            ax.scatter(
                [spot_x],
                [spot_y],
                s=marker_size,
                facecolors="none",
                edgecolors="#ffcc00",
                linewidths=1.8,
                zorder=4,
            )
            ax.annotate(
                labels[spot_idx],
                xy=(spot_x, spot_y),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8,
                color="black",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#333333", "alpha": 0.92},
                arrowprops={"arrowstyle": "-", "color": "#333333", "lw": 0.8},
                zorder=5,
            )
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_title(f"{title_prefix} ({'Pixel Y Flipped' if compare_yflip else 'Raw Pixel Y'})")
    ax.axis("off")

    fig.tight_layout()

    saved_path = None
    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        saved_path = str(out)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return saved_path
