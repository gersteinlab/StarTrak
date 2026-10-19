#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np


os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from libexec.utils import norm_pixel_name


def open_text(path: str | Path):
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw train embedding clusters on spatial coordinates."
    )
    parser.add_argument("--embedding-tsv", required=True)
    parser.add_argument("--spot-meta-tsv", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cluster-counts", default="5,15,20,30")
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def parse_cluster_counts(text: str) -> list[int]:
    counts: list[int] = []
    for item in str(text).replace(";", ",").split(","):
        value = item.strip()
        if value == "":
            continue
        count = int(value)
        if count <= 0:
            raise ValueError(f"Cluster count must be positive: {value}")
        counts.append(count)
    if not counts:
        raise ValueError("--cluster-counts did not contain any positive integers")
    if len(counts) > 4:
        raise ValueError("This panel supports at most four cluster counts")
    return counts


def load_embedding_matrix(embedding_tsv: str | Path) -> tuple[list[str], np.ndarray]:
    spots: list[str] = []
    rows: list[list[float]] = []
    with open_text(embedding_tsv) as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise ValueError(f"Embedding TSV has no feature columns: {embedding_tsv}")
        for row in reader:
            if len(row) < 2:
                continue
            try:
                values = [float(x) for x in row[1:]]
            except ValueError:
                continue
            spots.append(str(row[0]))
            rows.append(values)
    if not rows:
        raise ValueError(f"Embedding TSV has no usable rows: {embedding_tsv}")
    return spots, np.asarray(rows, dtype=np.float64)


def load_spatial_coordinate_map(spot_meta_tsv: str | Path) -> dict[str, tuple[float, float]]:
    with open_text(spot_meta_tsv) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        key_col = "spot" if "spot" in fieldnames else ("pixel" if "pixel" in fieldnames else None)
        if key_col is None:
            raise ValueError("spot_meta TSV must contain a spot or pixel column")
        if {"imageX", "imageY"}.issubset(fieldnames):
            coord_cols = ("imageX", "imageY", "image")
        elif {"x_pixel", "y_pixel"}.issubset(fieldnames):
            coord_cols = ("x_pixel", "y_pixel", "image")
        elif {"X", "Y"}.issubset(fieldnames):
            coord_cols = ("X", "Y", "array")
        else:
            raise ValueError("spot_meta TSV must contain imageX/imageY, x_pixel/y_pixel, or X/Y columns")
        out: dict[str, tuple[float, float]] = {}
        for row in reader:
            key = norm_pixel_name(str(row.get(key_col, "")).strip())
            if key == "" or key in out:
                continue
            try:
                first = float(str(row.get(coord_cols[0], "")))
                second = float(str(row.get(coord_cols[1], "")))
            except ValueError:
                continue
            if not math.isfinite(first) or not math.isfinite(second):
                continue
            if coord_cols[2] == "array":
                x = second / 2.0
                y = -first * math.sqrt(3.0) / 2.0
            else:
                x = first
                y = -second
            out[key] = (float(x), float(y))
    if not out:
        raise ValueError(f"No usable spatial coordinates loaded from {spot_meta_tsv}")
    return out


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    raw = np.asarray(labels, dtype=np.int64)
    unique, counts = np.unique(raw, return_counts=True)
    order = sorted(zip(unique.tolist(), counts.tolist()), key=lambda item: (-int(item[1]), int(item[0])))
    mapping = {int(old): idx + 1 for idx, (old, _count) in enumerate(order)}
    return np.asarray([mapping[int(x)] for x in raw.tolist()], dtype=np.int32)


def graph_cluster_embedding(embedding: np.ndarray, n_clusters: int, *, knn_k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.preprocessing import StandardScaler

    z = StandardScaler().fit_transform(np.asarray(embedding, dtype=np.float64))
    n = int(z.shape[0])
    k = max(1, min(int(n_clusters), n))
    if k <= 1:
        return np.ones(n, dtype=np.int32)
    n_neighbors = max(1, min(int(knn_k), n - 1))
    try:
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            assign_labels="kmeans",
            random_state=int(seed),
            n_init=20,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = model.fit_predict(z)
    except Exception:
        try:
            model = KMeans(n_clusters=k, random_state=int(seed), n_init="auto")
            labels = model.fit_predict(z)
        except (TypeError, ValueError):
            model = KMeans(n_clusters=k, random_state=int(seed), n_init=20)
            labels = model.fit_predict(z)
    return relabel_by_size(labels)


def render_embedding_cluster_grid(
    *,
    figure_path: Path,
    x: np.ndarray,
    y: np.ndarray,
    labels_by_k: dict[int, np.ndarray],
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = list(labels_by_k.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=int(dpi))
    axes_flat = axes.reshape(-1)
    point_size = max(2.0, min(12.0, 22000.0 / max(float(len(x)), 1.0)))
    for ax, k in zip(axes_flat, counts):
        labels = np.asarray(labels_by_k[int(k)], dtype=np.int32)
        denom = max(int(labels.max(initial=1)) - 1, 1)
        try:
            cmap = plt.get_cmap("turbo")
        except ValueError:
            cmap = plt.get_cmap("nipy_spectral")
        ax.scatter(
            x,
            y,
            c=(labels - 1) / float(denom),
            cmap=cmap,
            s=point_size,
            linewidths=0.0,
            alpha=0.9,
        )
        ax.set_title(f"Embedding graph clusters (k={int(k)})", fontsize=12, fontweight="bold")
        ax.set_aspect("equal", "box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes_flat[len(counts) :]:
        ax.axis("off")
    fig.suptitle("Train embedding clusters mapped to spatial coordinates", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_embedding_cluster_outputs(
    *,
    embedding_tsv: str | Path,
    spot_meta_tsv: str | Path,
    sample_id: str,
    out_dir: Path,
    cluster_counts: list[int],
    knn_k: int,
    seed: int,
    dpi: int,
) -> tuple[Path, Path]:
    spots, embedding = load_embedding_matrix(embedding_tsv)
    coord_map = load_spatial_coordinate_map(spot_meta_tsv)
    plot_indices: list[int] = []
    xs: list[float] = []
    ys: list[float] = []
    for idx, spot in enumerate(spots):
        coord = coord_map.get(norm_pixel_name(spot))
        if coord is None:
            continue
        plot_indices.append(idx)
        xs.append(coord[0])
        ys.append(coord[1])
    if len(plot_indices) < 2:
        raise ValueError("Fewer than two embedding spots matched spatial coordinates")
    labels_by_k: dict[int, np.ndarray] = {}
    for k in cluster_counts:
        labels_by_k[int(k)] = graph_cluster_embedding(embedding, int(k), knn_k=int(knn_k), seed=int(seed) + int(k))
    suffix = "_".join(str(int(k)) for k in cluster_counts)
    labels_path = out_dir / f"{sample_id}_train_embedding_clusters_k{suffix}.tsv"
    figure_path = out_dir / f"{sample_id}_train_embedding_clusters_k{suffix}.png"
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    plot_index_set = set(plot_indices)
    coord_by_index = {idx: coord_map.get(norm_pixel_name(spots[idx])) for idx in range(len(spots))}
    with open(labels_path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["spot", "has_spatial_coord", "plot_x", "plot_y", *[f"cluster_k{int(k)}" for k in cluster_counts]])
        for idx, spot in enumerate(spots):
            coord = coord_by_index[idx]
            writer.writerow(
                [
                    spot,
                    int(idx in plot_index_set),
                    "" if coord is None else f"{coord[0]:.12g}",
                    "" if coord is None else f"{coord[1]:.12g}",
                    *[int(labels_by_k[int(k)][idx]) for k in cluster_counts],
                ]
            )
    plot_idx_array = np.asarray(plot_indices, dtype=np.int64)
    render_embedding_cluster_grid(
        figure_path=figure_path,
        x=np.asarray(xs, dtype=np.float64),
        y=np.asarray(ys, dtype=np.float64),
        labels_by_k={int(k): labels_by_k[int(k)][plot_idx_array] for k in cluster_counts},
        dpi=int(dpi),
    )
    return figure_path, labels_path


def main() -> int:
    args = parse_args()
    cluster_counts = parse_cluster_counts(args.cluster_counts)
    figure_path, labels_path = write_embedding_cluster_outputs(
        embedding_tsv=args.embedding_tsv,
        spot_meta_tsv=args.spot_meta_tsv,
        sample_id=args.sample_id,
        out_dir=Path(args.out_dir),
        cluster_counts=cluster_counts,
        knn_k=int(args.knn_k),
        seed=int(args.seed),
        dpi=int(args.dpi),
    )
    print(f"[INFO] train embedding cluster grid: {figure_path}")
    print(f"[INFO] train embedding cluster labels: {labels_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
