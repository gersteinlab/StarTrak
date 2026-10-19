from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _subsample_indices(n: int, max_n: int, seed: int = 0) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    return rng.choice(n, size=max_n, replace=False)


def choose_k_by_silhouette(
    Z: np.ndarray,
    k_list: Iterable[int] = range(2, 13),
    sample_n: int = 5000,
    seed: int = 0,
) -> Tuple[int, Dict[int, float]]:
    """Choose k by silhouette on a subsample."""
    Z = np.asarray(Z, dtype=float)
    Zs = StandardScaler().fit_transform(Z)

    idx = _subsample_indices(Zs.shape[0], sample_n, seed=seed)
    Z_sub = Zs[idx]

    scores: Dict[int, float] = {}
    best_k, best_score = None, -1e9

    for k in k_list:
        try:
            km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
        except TypeError:
            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(Z_sub)
        if len(np.unique(labels)) < 2:
            scores[int(k)] = np.nan
            continue
        s = silhouette_score(Z_sub, labels, metric="euclidean")
        scores[int(k)] = float(s)
        if s > best_score:
            best_score, best_k = s, int(k)
    if best_k is None:
        best_k = int(list(k_list)[0])
    return best_k, scores


def cluster_embedding_kmeans(Z: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    Zs = StandardScaler().fit_transform(Z)
    try:
        km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    except TypeError:
        km = KMeans(n_clusters=k, random_state=seed, n_init=20)
    labels = km.fit_predict(Zs)
    return labels


def cluster_distance_agglomerative(D: np.ndarray, k: int) -> np.ndarray:
    """Cluster by a precomputed distance matrix."""
    D = np.asarray(D, dtype=float)
    try:
        model = AgglomerativeClustering(
            n_clusters=k, metric="precomputed", linkage="average"
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=k, affinity="precomputed", linkage="average"
        )
    labels = model.fit_predict(D)
    return labels


def spatial_neighbor_purity(
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    k: int = 6,
) -> float:
    """For each point, fraction of k nearest spatial neighbors with same label."""
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    coords = np.hstack([x, y])
    labels = np.asarray(labels)

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(coords)
    ind = nn.kneighbors(coords, return_distance=False)[:, 1:]
    purity = np.mean(labels[ind] == labels[:, None])
    return float(purity)


def plot_spatial_clusters(
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    image: Optional[np.ndarray] = None,
    title: str = "Spatial clusters",
    max_points: int = 60000,
    seed: int = 0,
    out_path: Optional[str] = None,
    point_size: int = 4,
    invert_y_axis: bool = False,
) -> None:
    x = np.asarray(x)
    y = np.asarray(y)
    labels = np.asarray(labels)

    idx = _subsample_indices(len(labels), max_points, seed=seed)

    plt.figure(figsize=(7, 7))
    if image is not None:
        plt.imshow(image)
    plt.scatter(x[idx], y[idx], c=labels[idx], s=point_size, linewidths=0, alpha=0.85)
    if invert_y_axis:
        plt.gca().invert_yaxis()
    plt.title(title)
    plt.axis("off")

    if out_path is not None:
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
    plt.show()


def plot_embedding_2d(
    Z: np.ndarray,
    labels: Optional[np.ndarray] = None,
    method: str = "umap",
    seed: int = 0,
    max_points: int = 60000,
    out_path: Optional[str] = None,
    point_size: int = 4,
) -> None:
    """Project embedding to 2D for visualization."""
    Z = np.asarray(Z, dtype=float)
    Zs = StandardScaler().fit_transform(Z)

    idx = _subsample_indices(Zs.shape[0], max_points, seed=seed)
    Zs = Zs[idx]
    lab = None if labels is None else np.asarray(labels)[idx]

    if method.lower() == "umap":
        try:
            import umap

            reducer = umap.UMAP(
                n_components=2,
                random_state=seed,
                n_neighbors=15,
                min_dist=0.3,
            )
            Z2 = reducer.fit_transform(Zs)
            title = "UMAP of embedding"
        except ImportError:
            method = "pca"
    if method.lower() == "pca":
        pca = PCA(n_components=2, random_state=seed)
        Z2 = pca.fit_transform(Zs)
        title = "PCA of embedding"
    plt.figure(figsize=(7, 6))
    if lab is None:
        plt.scatter(Z2[:, 0], Z2[:, 1], s=point_size, linewidths=0, alpha=0.8)
    else:
        plt.scatter(Z2[:, 0], Z2[:, 1], c=lab, s=point_size, linewidths=0, alpha=0.8)
    plt.title(title)
    plt.xlabel("dim1")
    plt.ylabel("dim2")

    if out_path is not None:
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
    plt.show()


def compute_cluster_metrics(
    Z: np.ndarray,
    labels: np.ndarray,
    sample_n: int = 5000,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute standard clustering metrics on a subsample."""
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)

    Zs = StandardScaler().fit_transform(Z)
    idx = _subsample_indices(Zs.shape[0], sample_n, seed=seed)
    Z_sub = Zs[idx]
    y_sub = labels[idx]

    metrics: Dict[str, float] = {}
    if len(np.unique(y_sub)) >= 2:
        metrics["silhouette"] = float(silhouette_score(Z_sub, y_sub))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(Z_sub, y_sub))
        metrics["davies_bouldin"] = float(davies_bouldin_score(Z_sub, y_sub))
    else:
        metrics["silhouette"] = np.nan
        metrics["calinski_harabasz"] = np.nan
        metrics["davies_bouldin"] = np.nan
    return metrics


def evaluate_embedding(
    Z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    image: Optional[np.ndarray] = None,
    out_dir: str = "eval_out",
    k_list: Iterable[int] = range(2, 13),
    choose_k_sample_n: int = 5000,
    seed: int = 0,
    method: str = "kmeans",
    D: Optional[np.ndarray] = None,
    plot_max_points: int = 60000,
    invert_y_axis: bool = False,
) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)

    best_k, sil_scores = choose_k_by_silhouette(
        Z,
        k_list=k_list,
        sample_n=choose_k_sample_n,
        seed=seed,
    )
    print(f"[choose_k] best_k = {best_k}")
    print("[choose_k] silhouette scores:", sil_scores)

    ks = list(sil_scores.keys())
    vs = [sil_scores[k] for k in ks]
    plt.figure(figsize=(6, 4))
    plt.plot(ks, vs, marker="o")
    plt.xlabel("k")
    plt.ylabel("silhouette (subsample)")
    plt.title("Choose k by silhouette")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "silhouette_vs_k.png"), dpi=200)
    plt.show()

    if method == "kmeans":
        labels = cluster_embedding_kmeans(Z, best_k, seed=seed)
    elif method == "agglom_on_distance":
        if D is None:
            raise ValueError(
                "method='agglom_on_distance' requires D (precomputed distance matrix)."
            )
        labels = cluster_distance_agglomerative(D, best_k)
    else:
        raise ValueError(f"Unknown method: {method}")
    metrics = compute_cluster_metrics(Z, labels, sample_n=choose_k_sample_n, seed=seed)
    sp_purity = spatial_neighbor_purity(x, y, labels, k=6)
    print("[metrics] clustering:", metrics)
    print(f"[metrics] spatial_neighbor_purity(k=6): {sp_purity:.4f}")

    np.save(os.path.join(out_dir, "cluster_labels.npy"), labels)

    plot_spatial_clusters(
        x,
        y,
        labels,
        image=image,
        title=f"Spatial clusters (k={best_k}, {method})",
        max_points=plot_max_points,
        seed=seed,
        out_path=os.path.join(out_dir, "spatial_clusters.png"),
        point_size=4,
        invert_y_axis=invert_y_axis,
    )

    plot_embedding_2d(
        Z,
        labels=labels,
        method="umap",
        seed=seed,
        max_points=plot_max_points,
        out_path=os.path.join(out_dir, "embedding_umap_or_pca.png"),
        point_size=4,
    )

    return {
        "best_k": best_k,
        "silhouette_scores": sil_scores,
        "labels": labels,
        "metrics": metrics,
        "spatial_neighbor_purity": sp_purity,
    }
