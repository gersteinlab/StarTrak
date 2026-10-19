#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated embedding pipeline converted from notebook workflow.

This script builds either:
  1) expression PCA and the selected encoder using available feature views,
  2) a legacy mutation-guided multimodal embedding when explicitly requested, or
  3) VAF-ranked mutation candidates when ranking is explicitly requested.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


REPO_ROOT = _repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spVarpy import defaults
from spVarpy.variant_quality import (
    load_variant_annotation_failures,
    load_variant_quality_evidence,
    load_variant_quality_failures,
    merge_variant_failure_maps,
    variant_failed_quality,
    variant_failure_reason,
    variant_quality_key,
)
from libexec.mm_scope import is_mm_variant, validate_rank_scope


def vafrank_score_tsv_path(path: Path) -> Path:
    name = path.name
    if name.endswith(".tsv.gz"):
        stem = name[:-7]
    elif name.endswith(".tsv"):
        stem = name[:-4]
    else:
        stem = path.stem
    return path.with_name(f"{stem}_scores.tsv")


def rank_vafrank_manifest(manifest, mm_ranking: str):
    import numpy as np
    import pandas as pd

    manifest = manifest.copy()
    manifest["vafrank_score"] = pd.to_numeric(manifest["vafrank_score"], errors="coerce")
    manifest = manifest.sort_values("vafrank_score", ascending=False, na_position="last", kind="mergesort")
    is_mm = manifest["source"].astype(str).eq("mm") | manifest["variant"].astype(str).str.startswith("mm_")
    if mm_ranking == "exclude":
        manifest = manifest.loc[~is_mm].copy()
        is_mm = is_mm.loc[manifest.index]
    if mm_ranking == "joint":
        manifest["_raw_vafrank_rank"] = np.arange(1, len(manifest) + 1, dtype=int)
    else:
        manifest["_raw_vafrank_rank"] = manifest.groupby(is_mm, sort=False).cumcount() + 1
    manifest["mm_ranking"] = mm_ranking
    return manifest.reset_index(drop=True)


def normalize_spot_ids(values: Iterable[Any]) -> pd.Index:
    import pandas as _pd

    idx = _pd.Index(values).astype(str).str.strip()
    return idx.str.replace("x", "_", regex=False)


CELL_RE = re.compile(r"\d+/\d+")
GENE_HEADER_NAMES = {"gene", "genes", "feature", "features", "gene_id", "geneid", "symbol", "gene_name"}


def load_expression_matrix(
    exp_mat_path: Path,
    *,
    expected_spots: Optional[Sequence[str]] = None,
    sample_size: int = 128,
) -> pd.DataFrame:
    """
    Load expression matrix from either:
      1) Wide matrix: first column=spot, remaining columns=features.
      2) Sparse triplet TSV: columns exactly [obs, var, value].
      3) Gene-by-spot wide matrix: first column=gene, remaining columns=spots.
    """
    import pandas as pd

    header = pd.read_csv(exp_mat_path, sep="\t", nrows=0, low_memory=False)

    # Sparse triplet mode: obs / var / value
    if list(header.columns) == ["obs", "var", "value"]:
        df = pd.read_csv(exp_mat_path, sep="\t", low_memory=False)
        if df.empty:
            raise ValueError(f"Expression sparse table is empty: {exp_mat_path}")
        df["obs"] = df["obs"].astype(str)
        df["var"] = df["var"].astype(str)
        df["value"] = pd.to_numeric(df["value"], errors="raise")
        expr = (
            df.pivot_table(
                index="obs",
                columns="var",
                values="value",
                aggfunc="sum",
                fill_value=0,
            )
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        return expr
    # Default wide matrix mode: first column is spot id.
    expr = pd.read_csv(exp_mat_path, sep="\t", index_col=0, low_memory=False)
    transpose = False

    expected_spot_set = None
    if expected_spots is not None:
        expected_spot_set = set(normalize_spot_ids(expected_spots).tolist())
    if expected_spot_set:
        row_ids = normalize_spot_ids(expr.index[:sample_size]).tolist()
        col_ids = normalize_spot_ids(expr.columns[:sample_size]).tolist()
        row_hits = sum(1 for x in row_ids if x in expected_spot_set)
        col_hits = sum(1 for x in col_ids if x in expected_spot_set)
        if col_hits > row_hits:
            transpose = True
        elif row_hits > 0:
            transpose = False
    if not transpose:
        first_col_name = str(header.columns[0]).strip().lower() if len(header.columns) > 0 else ""
        if first_col_name in GENE_HEADER_NAMES:
            transpose = True
    if transpose:
        expr = expr.T
        print(f"[INFO] Expression matrix detected as gene-by-spot; transposed automatically: {exp_mat_path}")
    return expr


def randomized_expression_pca(
    matrix: Any,
    *,
    n_components: int,
    seed: int,
) -> Tuple[Any, Any]:
    """Return a deterministic randomized-SVD PCA basis and variance ratios."""
    import numpy as np

    values = np.asarray(matrix, dtype=np.float64)
    n_rows, n_cols = values.shape
    rank = min(int(n_components), n_rows - 1, n_cols)
    if rank < 1:
        raise ValueError(f"Not enough rank for expression PCA: shape={values.shape}")
    sketch_rank = min(n_cols, rank + min(20, max(5, rank)))
    rng = np.random.default_rng(int(seed))
    omega = rng.standard_normal((n_cols, sketch_rank), dtype=np.float64)
    y = values @ omega
    for _ in range(3):
        q, _ = np.linalg.qr(y, mode="reduced")
        z, _ = np.linalg.qr(values.T @ q, mode="reduced")
        y = values @ z
    q, _ = np.linalg.qr(y, mode="reduced")
    small = q.T @ values
    u_small, singular_values, _ = np.linalg.svd(small, full_matrices=False)
    scores = (q @ u_small[:, :rank]) * singular_values[:rank]
    explained = singular_values[:rank] ** 2 / max(1, n_rows - 1)
    total_variance = float(np.var(values, axis=0, ddof=1).sum()) if n_rows > 1 else 0.0
    ratio = explained / total_variance if total_variance > 0.0 else np.zeros_like(explained)
    return scores.astype(np.float64), ratio.astype(np.float64)


def build_expression_only_pca(
    expression: Any,
    *,
    n_hvg: int = defaults.EXPRESSION_N_HVG,
    variance_target: float = defaults.EXPRESSION_VARIANCE_TARGET,
    max_pcs: int = defaults.EXPRESSION_MAX_PCS,
    basis_pcs: int = defaults.EXPRESSION_BASIS_PCS,
    seed: int = defaults.SPVAR_SEED,
) -> Tuple[Any, Dict[str, Any]]:
    """Normalize counts and build the default expression-only dynamic PCA."""
    import numpy as np
    from scipy import sparse

    if not 0.0 < float(variance_target) <= 1.0:
        raise ValueError("Expression PCA variance target must be in (0, 1].")
    if int(max_pcs) < 1 or int(basis_pcs) < 1:
        raise ValueError("Expression PCA component limits must be positive.")
    raw = expression.to_numpy(dtype=np.float64, copy=False)
    if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] < 2:
        raise ValueError(f"Expression matrix is too small: {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("Expression count matrix contains non-finite values.")
    if float(raw.min(initial=0.0)) < 0.0:
        raise ValueError("Expression count matrix contains negative values.")
    counts = sparse.csr_matrix(raw)

    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    gene_keep = detected >= min(3, counts.shape[0])
    counts = counts[:, gene_keep].tocsr()
    if counts.shape[1] < 2:
        raise ValueError("Fewer than two genes remain after detection filtering.")
    library_size = np.asarray(counts.sum(axis=1)).ravel()
    if np.any(library_size <= 0.0):
        bad = np.flatnonzero(library_size <= 0.0)
        raise ValueError(
            f"{bad.size} spots have zero expression library size; examples={bad[:5].tolist()}"
        )
    normalized = counts.multiply((1.0e4 / library_size)[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)

    mean = np.asarray(normalized.mean(axis=0)).ravel()
    mean_square = np.asarray(normalized.power(2).mean(axis=0)).ravel()
    variance = np.maximum(mean_square - mean * mean, 0.0)
    hvg_count = min(max(2, int(n_hvg)), normalized.shape[1])
    hvg_idx = np.argpartition(variance, -hvg_count)[-hvg_count:]
    hvg_idx = hvg_idx[np.argsort(variance[hvg_idx], kind="stable")[::-1]]

    scaled = normalized[:, hvg_idx].toarray().astype(np.float64, copy=False)
    scaled -= scaled.mean(axis=0, keepdims=True)
    scale = scaled.std(axis=0, ddof=1)
    nonconstant = scale > 1.0e-8
    scaled = scaled[:, nonconstant]
    scale = scale[nonconstant]
    if scaled.shape[1] < 1:
        raise ValueError("No nonconstant highly variable genes remain for expression PCA.")
    scaled /= scale[None, :]
    np.clip(scaled, -10.0, 10.0, out=scaled)

    scores, explained_ratio = randomized_expression_pca(
        scaled,
        n_components=max(int(basis_pcs), int(max_pcs)),
        seed=int(seed),
    )
    limit = min(int(max_pcs), int(scores.shape[1]))
    cumulative = 0.0
    selected = limit
    target_reached = False
    for index, ratio in enumerate(explained_ratio[:limit], start=1):
        cumulative += float(ratio)
        if cumulative >= float(variance_target):
            selected = index
            target_reached = True
            break
    selected_scores = scores[:, :selected]
    metadata: Dict[str, Any] = {
        "embedding_mode": "expression_only_pca",
        "mutation_embedding_used": False,
        "cell_count": int(counts.shape[0]),
        "input_gene_count_after_detection_filter": int(counts.shape[1]),
        "hvg_requested": int(n_hvg),
        "hvg_used": int(scaled.shape[1]),
        "variance_target": float(variance_target),
        "max_pcs": int(max_pcs),
        "basis_pcs_requested": int(basis_pcs),
        "basis_pcs_used": int(scores.shape[1]),
        "selected_pcs": int(selected),
        "target_reached_before_cap": bool(target_reached),
        "cumulative_explained_variance_at_selected_pcs": float(
            explained_ratio[:selected].sum()
        ),
        "normalization": "library_size_1e4_log1p",
        "gene_selection": "top_variance_after_log_normalization",
        "scaling": "center_unit_variance_clip_10",
        "pca": "randomized_svd_3_power_iterations",
        "seed": int(seed),
        "explained_variance_ratio": explained_ratio.tolist(),
        "library_size_min": float(library_size.min()),
        "library_size_median": float(np.median(library_size)),
        "library_size_max": float(library_size.max()),
    }
    return selected_scores, metadata


def train_multimodal_embedding(
    args: argparse.Namespace,
    modalities: Dict[str, Any],
    modality_specs: Dict[str, Any],
    spot_order: List[str],
):
    """Train ED-supervised fusion or a full autoencoder on the supplied feature views."""
    from spVarpy import PhyloEmbedder
    from spVarpy.model import ModelConfig
    from spVarpy.trainer import TrainConfig
    from spVarpy.variants import BootstrapConfig

    if args.encoder4encode == "fusion" and len(modalities) < 2:
        raise ValueError("Multimodal training requires at least two input modalities.")
    if int(args.max_epochs) <= 0:
        raise ValueError("Multimodal embedding requires --max-epochs > 0.")
    somatic_file = (
        Path(args.somatic_file).resolve()
        if args.somatic_file
        else Path(args.output_dir).resolve() / "somatic.mat.gz"
    )
    if args.encoder4encode in {"fusion", "multiview_mut"} and not somatic_file.is_file():
        raise FileNotFoundError(
            "The selected encoder requires ALT/depth variants via "
            f"--somatic-file; missing: {somatic_file}"
        )
    fit_kwargs: Dict[str, Any] = {
        "modalities": modalities,
        "somatic_file": str(somatic_file) if args.encoder4encode in {"fusion", "multiview_mut"} else None,
        "spot_order": spot_order,
        "spot_name_transform": lambda s: str(s).strip().replace("x", "_"),
        "return_distance_matrix": False,
    }
    if args.encoder4encode == "fusion" and args.somatic_weight_tsv:
        weights, null_mean, null_sd = load_somatic_training_metadata_tsv(
            Path(args.somatic_weight_tsv), somatic_file,
        )
        fit_kwargs.update(
            somatic_weights=weights, somatic_null_mean=null_mean, somatic_null_sd=null_sd,
        )
    embedder = PhyloEmbedder(
        model_cfg=ModelConfig(emb_dim=int(args.emb_dim), encoder=args.encoder4encode),
        train_cfg=TrainConfig(
            max_epochs=int(args.max_epochs),
            ed_normalization=args.ed_normalization,
            lr=float(args.lr),
            max_grad_norm=float(args.max_grad_norm),
            lambda_pos=float(args.lambda_pos),
            lambda_residual=float(args.lambda_residual),
            log_every=int(args.log_every),
        ),
        bootstrap_cfg=BootstrapConfig(drop_threshold=0.0),
        modality_specs=modality_specs,
        device=str(args.device),
        seed=int(args.seed),
    )
    print(
        f"[INFO] Train multimodal neural network: modalities={','.join(modalities)}, "
        f"epochs={args.max_epochs}, lr={args.lr}, encoder={args.encoder4encode}",
        flush=True,
    )
    return embedder.fit(**fit_kwargs)


def save_training_calibration(embedding_path: Path, train_result, spot_order) -> dict:
    """Publish the calibration actually used, never the input ranking's null."""
    import numpy as np

    path = Path(str(embedding_path) + ".training_null.tsv")
    mode = (
        train_result.null_calibration_mode
        if train_result is not None else "not_trained_single_modality"
    )
    ids = list(train_result.variant_ids or []) if train_result is not None else []
    means = train_result.null_mean if train_result is not None else None
    sds = train_result.null_sd if train_result is not None else None
    weights = train_result.variant_weights if train_result is not None else None
    if (means is None) != (sds is None):
        raise ValueError("Training returned an incomplete null calibration.")
    if means is not None and (len(means) != len(ids) or len(sds) != len(ids)):
        raise ValueError("Training null rows do not align with variant IDs.")
    if ids and (weights is None or len(weights) != len(ids)):
        raise ValueError("Training weights do not align with variant IDs.")
    if means is not None and (not np.isfinite(means).all() or not np.isfinite(sds).all() or np.any(np.asarray(sds) <= 0)):
        raise ValueError("Training returned a non-finite or non-positive null calibration.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["variant_id", "null_distribution_mean", "null_distribution_sd", "weight"])
        for i, variant_id in enumerate(ids):
            writer.writerow([
                variant_id,
                "" if means is None else f"{float(means[i]):.17g}",
                "" if sds is None else f"{float(sds[i]):.17g}",
                f"{float(weights[i]):.17g}",
            ])
    digest = hashlib.sha256()
    with embedding_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = {
        "null_calibration_mode": mode,
        "embedding_sha256": digest.hexdigest(),
        "spot_order": [str(spot) for spot in spot_order],
        "n_variants": len(ids),
        "variant_sampling": "none",
        "variant_weights": "not_used" if mode == "not_applicable_autoencoder" else "fixed_rrf",
        "training_null_tsv": str(path),
    }
    save_json(Path(str(path) + ".metadata.json"), metadata)
    return metadata


def run_default_nonmutation_embedding(args: argparse.Namespace) -> None:
    """Train the selected encoder; fusion retains its single-modality passthrough."""
    import numpy as np
    import pandas as pd

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_id = str(args.sample_id)
    exp_mat = Path(args.exp_mat).resolve() if args.exp_mat else None
    if exp_mat is not None and not exp_mat.is_file():
        raise FileNotFoundError(f"Missing expression matrix: {exp_mat}")
    if args.module_embedding_tsv:
        raise SystemExit(
            "--module-embedding-tsv requires explicit --mutation-guided-embedding; "
            "the default embedding excludes mutation-profile inputs."
        )
    spot_meta_tsv = Path(args.spot_meta_tsv).resolve() if args.spot_meta_tsv else None
    if spot_meta_tsv is not None and not spot_meta_tsv.is_file():
        raise FileNotFoundError(f"Missing spot metadata: {spot_meta_tsv}")
    spot_meta = load_spot_meta_strict(spot_meta_tsv) if spot_meta_tsv is not None else None
    scores = None
    if exp_mat is not None:
        expr = load_expression_matrix(
            exp_mat,
            expected_spots=(spot_meta.index.tolist() if spot_meta is not None else None),
        )
        expr.index = normalize_spot_ids(expr.index)
        if bool(expr.index.duplicated().any()):
            duplicated = expr.index[expr.index.duplicated()].unique().tolist()
            raise ValueError(f"Duplicate expression spot IDs after normalization: {duplicated[:5]}")
        expr = expr.apply(pd.to_numeric, errors="raise")
        if spot_meta is not None:
            common = expr.index[expr.index.isin(spot_meta.index)]
            if len(common) < 2:
                raise ValueError("Fewer than two overlapping spots between expression and spot metadata.")
            expr = expr.loc[common]
        elif expr.shape[0] < 2:
            raise ValueError("Expression matrix contains fewer than two spots.")
        scores, metadata = build_expression_only_pca(
            expr,
            n_hvg=int(args.expression_pca_hvg),
            variance_target=float(args.expression_pca_variance_target),
            max_pcs=int(args.expression_pca_max_pcs),
            basis_pcs=int(args.expression_pca_basis_pcs),
            seed=int(args.seed),
        )
        spot_order = expr.index.astype(str).tolist()
    else:
        if spot_meta is None:
            raise ValueError("Embedding without expression requires spot metadata with spatial coordinates.")
        spot_order = spot_meta.index.astype(str).tolist()
        somatic_file = Path(args.somatic_file) if args.somatic_file else out_dir / "somatic.mat.gz"
        if args.encoder4encode in {"fusion", "multiview_mut"} and somatic_file.is_file():
            # Only the header is needed; do not scan the RNA counts again.
            with open_text_path(somatic_file) as handle:
                header = next(csv.reader(handle, delimiter="\t"), [])
            matrix_spots = normalize_spot_ids(header[1:])
            if len(set(matrix_spots)) != len(matrix_spots):
                raise ValueError("Duplicate supervision spot IDs after normalization.")
            spot_order = [spot for spot in matrix_spots if spot in spot_meta.index]
        if len(spot_order) < 2:
            raise ValueError("Fewer than two matching spatial spots for embedding.")
        metadata = {"selected_pcs": 0, "cell_count": len(spot_order), "seed": int(args.seed)}
    aligned_meta = spot_meta.loc[spot_order].copy() if spot_meta is not None else None
    spatial_features = None
    image_x = None
    image_y = None
    image_coordinates_need_y_flip = False
    spatial_coordinate_columns = None
    if aligned_meta is not None:
        if "imageX" in aligned_meta.columns and "imageY" in aligned_meta.columns:
            spatial_features = aligned_meta[["imageX", "imageY"]].to_numpy(dtype=np.float32)
            image_x = spatial_features[:, 0]
            image_y = spatial_features[:, 1]
            image_coordinates_need_y_flip = True
            spatial_coordinate_columns = ["imageX", "imageY"]
        elif "X" in aligned_meta.columns and "Y" in aligned_meta.columns:
            spatial_features = aligned_meta[["X", "Y"]].to_numpy(dtype=np.float32)
            image_x = spatial_features[:, 0]
            image_y = spatial_features[:, 1]
            spatial_coordinate_columns = ["X", "Y"]
    patho_img = Path(args.patho_img).resolve() if args.patho_img else None
    if patho_img is not None and not patho_img.is_file():
        raise FileNotFoundError(f"Missing pathology image: {patho_img}")
    pathology_features = None
    if patho_img is not None and spatial_features is not None:
        from spVarpy.utils import load_rgb_image, sample_image_rgb_features

        image_rgb = load_rgb_image(patho_img)
        sample_y = np.asarray(image_y, dtype=np.float32)
        if image_coordinates_need_y_flip:
            sample_y = (float(image_rgb.shape[0] - 1) - sample_y).astype(np.float32)
        image_xy = np.column_stack([image_x, sample_y]).astype(np.float32, copy=False)
        pathology_features = sample_image_rgb_features(image_rgb, image_xy, radius=2)
        if pathology_features.shape[1] < 1:
            pathology_features = None
    neural_network_epochs = 0
    training_loss_tsv = None
    training_result = None
    from spVarpy.modalities import ModalitySpec

    fit_modalities: Dict[str, Any] = {}
    modality_specs: Dict[str, ModalitySpec] = {}
    if scores is not None:
        fit_modalities["expression"] = scores.astype(np.float32, copy=False)
        modality_specs["expression"] = ModalitySpec(n_components=int(scores.shape[1]), scale=True)
    if spatial_features is not None:
        fit_modalities["spatial"] = spatial_features
        modality_specs["spatial"] = ModalitySpec(n_components=2, scale=True)
    if pathology_features is not None:
        fit_modalities["image"] = pathology_features.astype(np.float32, copy=False)
        modality_specs["image"] = ModalitySpec(
            n_components=int(pathology_features.shape[1]), scale=True,
        )
    if not fit_modalities:
        raise ValueError("No embedding modalities: supply expression or usable X/Y or imageX/imageY coordinates.")
    modality_names = list(fit_modalities)
    modality_weights = [1.0]
    embedding = scores if scores is not None else spatial_features
    embedding_mode = "expression_only_pca" if scores is not None else "spatial_only"
    output_columns = ([f"expression_PC{i + 1}" for i in range(scores.shape[1])]
                      if scores is not None else ["spatial_1", "spatial_2"])
    if len(fit_modalities) > 1 or args.encoder4encode in {"multiview", "multiview_mut"}:
        fit_res = train_multimodal_embedding(
            args=args,
            modalities=fit_modalities,
            modality_specs=modality_specs,
            spot_order=spot_order,
        )
        training_result = fit_res.train_result
        losses = np.asarray(fit_res.train_result.losses, dtype=np.float64)
        neural_network_epochs = int(losses.size)
        if neural_network_epochs != int(args.max_epochs) or not np.isfinite(losses).all():
            raise RuntimeError("Multimodal embedding training did not complete with finite losses.")
        training_loss_tsv = out_dir / f"{sample_id}_training_loss.tsv"
        with training_loss_tsv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["epoch", "loss"])
            writer.writerows(enumerate(losses.tolist(), start=1))
        embedding = np.asarray(fit_res.embedding, dtype=np.float64)
        modality_names = list(fit_res.train_result.modality_names or fit_modalities.keys())
        weights = fit_res.train_result.modality_weights
        modality_weights = (
            [float(value) for value in np.asarray(weights, dtype=np.float64).tolist()]
            if weights is not None
            else None
        )
        embedding_mode = "_".join(fit_modalities) + "_trained"
        output_columns = [f"emb_{i + 1}" for i in range(embedding.shape[1])]
    embedding_tsv_out = (
        Path(args.embedding_tsv_out).resolve()
        if args.embedding_tsv_out
        else (out_dir / f"{sample_id}_RNA_embedding.tsv").resolve()
    )
    embedding_tsv_out.parent.mkdir(parents=True, exist_ok=True)
    with embedding_tsv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["pixel", *output_columns])
        for spot, row in zip(spot_order, embedding):
            writer.writerow([spot, *[f"{float(value):.12g}" for value in row]])
    mutation_supervision_used = neural_network_epochs > 0 and args.encoder4encode == "fusion"
    metadata.update(save_training_calibration(embedding_tsv_out, training_result, spot_order))
    metadata.update(
        {
            "embedding_mode": embedding_mode,
            "sample_id": sample_id,
            "source_expression_matrix": str(exp_mat) if exp_mat is not None else None,
            "spot_meta_tsv_for_alignment": (
                str(spot_meta_tsv) if spot_meta_tsv is not None else None
            ),
            "output": str(embedding_tsv_out),
            "modalities": modality_names,
            "modality_weights": modality_weights,
            "fusion": (
                "not_required"
                if neural_network_epochs == 0
                else "multiview_autoencoder" if args.encoder4encode in {"multiview", "multiview_mut"}
                else "trained_multimodal_neural_network"
            ),
            "spatial_coordinate_columns": spatial_coordinate_columns,
            "spatial_features_used": bool(spatial_features is not None),
            "pathology_image": str(patho_img) if patho_img is not None else None,
            "pathology_features_used": bool(pathology_features is not None),
            "somatic_file_used": mutation_supervision_used or args.encoder4encode == "multiview_mut",
            "vafrank_embedding_used": False,
            "mutation_embedding_used": args.encoder4encode == "multiview_mut",
            "mutation_supervision_used": mutation_supervision_used,
            "neural_network_trained": neural_network_epochs > 0,
            "neural_network_epochs": neural_network_epochs,
            "training_max_epochs": int(args.max_epochs),
            "encoder": args.encoder4encode,
            "mutation_profile_variant_ids": [] if training_result is None else (training_result.mutation_variant_ids or []),
            "mutation_profile_variant_count": 0 if training_result is None else len(training_result.mutation_variant_ids or []),
            "mutation_input": "laplace_smoothed_vaf_and_coverage_mask" if args.encoder4encode == "multiview_mut" else None,
            "mutation_reconstruction": "per_variant_read_normalized_binomial_deviance" if args.encoder4encode == "multiview_mut" else None,
            "training_objective": ("balanced_reconstruction" if args.encoder4encode in {"multiview", "multiview_mut"} else "energy_distance") if neural_network_epochs else None,
            "ed_normalization": args.ed_normalization if mutation_supervision_used else None,
            "training_lr": float(args.lr) if neural_network_epochs else None,
            "training_loss_tsv": str(training_loss_tsv) if training_loss_tsv else None,
        }
    )
    metadata_path = embedding_tsv_out.with_suffix(embedding_tsv_out.suffix + ".metadata.json")
    save_json(metadata_path, metadata)
    save_json(
        out_dir / f"{sample_id}_embedding_inputs_summary.json",
        {
            "sample_id": sample_id,
            "embedding_mode": embedding_mode,
            "encoder": args.encoder4encode,
            "mutation_embedding_used": args.encoder4encode == "multiview_mut",
            "mutation_supervision_used": mutation_supervision_used,
            "neural_network_epochs": neural_network_epochs,
            "modalities": modality_names,
            "modality_weights": modality_weights,
            "inputs": {
                "expression_matrix": str(exp_mat) if exp_mat is not None else None,
                "spot_meta_tsv_for_alignment": (
                    str(spot_meta_tsv) if spot_meta_tsv is not None else None
                ),
                "pathology_image": str(patho_img) if patho_img is not None else None,
                "somatic_file": (
                    str(Path(args.somatic_file).resolve()) if args.somatic_file
                    else str(out_dir / "somatic.mat.gz")
                ) if mutation_supervision_used or args.encoder4encode == "multiview_mut" else None,
                "somatic_weight_tsv": str(args.somatic_weight_tsv) if mutation_supervision_used and args.somatic_weight_tsv else None,
            },
            "output": str(embedding_tsv_out),
            "selected_pcs": int(metadata["selected_pcs"]),
        },
    )
    print(
        f"[INFO] Saved default embedding: {embedding_tsv_out} "
        f"(mode={embedding_mode}, expression_pcs={metadata['selected_pcs']}, "
        f"modalities={','.join(modality_names)}, neural_network_epochs={neural_network_epochs}, "
        f"mutation_embedding_used={args.encoder4encode == 'multiview_mut'})"
    )


def load_spot_meta_strict(spot_meta_tsv: Path) -> pd.DataFrame:
    import pandas as _pd

    df = _pd.read_csv(spot_meta_tsv, sep="\t", low_memory=False)
    cols = list(df.columns)
    key_col = "spot" if "spot" in cols else ("pixel" if "pixel" in cols else None)
    if key_col is None:
        raise ValueError(
            f"{spot_meta_tsv} header mismatch. "
            f"Expected at least one key column: spot or pixel. "
            f"Got: {cols}"
        )
    out = df.copy()
    out["pixel"] = normalize_spot_ids(out[key_col])
    for col in ("X", "Y", "imageX", "imageY"):
        if col in out.columns:
            out[col] = _pd.to_numeric(out[col], errors="raise")
    if "tumor" in out.columns:
        out["tumor"] = _pd.to_numeric(out["tumor"], errors="raise").astype(float)
        bad_mask = (~out["tumor"].notna()) | (out["tumor"] < 0.0) | (out["tumor"] > 1.0)
        if bad_mask.any():
            bad_tumor = sorted(set(out.loc[bad_mask, "tumor"].astype(float).tolist()))[:10]
            raise ValueError(
                f"{spot_meta_tsv} column 'tumor' must be within [0,1], got invalid values: {bad_tumor}"
            )
    else:
        out["tumor"] = 0.0
    out = out.drop_duplicates("pixel", keep="first").set_index("pixel")
    return out


def open_text_path(path: Path):
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def load_somatic_training_metadata_tsv(
    weight_tsv: Path,
    somatic_file: Path,
) -> Tuple[List[float], Optional[List[float]], Optional[List[float]]]:
    weight_by_id: Dict[str, float] = {}
    null_by_id: Dict[str, Tuple[float, float]] = {}
    with open_text_path(weight_tsv) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Empty somatic weight TSV: {weight_tsv}")
        id_col = "variant_id" if "variant_id" in reader.fieldnames else reader.fieldnames[0]
        weight_col = "weight" if "weight" in reader.fieldnames else None
        if weight_col is None:
            raise ValueError(f"Somatic weight TSV has no weight column: {weight_tsv}")
        null_mean_col = "null_distribution_mean" if "null_distribution_mean" in reader.fieldnames else None
        null_sd_col = "null_distribution_sd" if "null_distribution_sd" in reader.fieldnames else None
        for row in reader:
            variant_id = str(row.get(id_col, "")).strip()
            if not variant_id:
                continue
            try:
                weight = float(row.get(weight_col, ""))
            except (TypeError, ValueError):
                continue
            if weight == weight and weight > 0.0:
                weight_by_id[variant_id] = weight
            if null_mean_col is not None and null_sd_col is not None:
                try:
                    null_mean = float(row.get(null_mean_col, ""))
                    null_sd = float(row.get(null_sd_col, ""))
                except (TypeError, ValueError):
                    continue
                if null_mean == null_mean and null_sd == null_sd and null_sd > 0.0:
                    null_by_id[variant_id] = (null_mean, null_sd)
    weights: List[float] = []
    null_mean_values: List[float] = []
    null_sd_values: List[float] = []
    have_null = bool(null_by_id)
    with open_text_path(somatic_file) as handle:
        next(handle, None)
        for line in handle:
            if not line.strip():
                continue
            variant_id = line.rstrip("\n").split("\t", 1)[0]
            weights.append(float(weight_by_id.get(variant_id, 0.0)))
            if have_null:
                null_mean, null_sd = null_by_id.get(variant_id, (float("nan"), float("nan")))
                null_mean_values.append(float(null_mean))
                null_sd_values.append(float(null_sd))
    if not weights:
        raise ValueError(f"Somatic file has no variants: {somatic_file}")
    if sum(weights) <= 1e-12:
        raise ValueError(f"No somatic matrix variant IDs matched weights from: {weight_tsv}")
    return (
        weights,
        null_mean_values if have_null else None,
        null_sd_values if have_null else None,
    )


def parse_module_embedding_specs(values: Optional[Sequence[str]]) -> List[Tuple[str, str]]:
    specs: List[Tuple[str, str]] = []
    for raw in values or []:
        text = str(raw).strip()
        if not text:
            continue
        if "=" in text:
            name, path = text.split("=", 1)
            name = name.strip()
            path = path.strip()
        else:
            path = text
            name = Path(path).name
        if not name or not path:
            raise ValueError(f"Invalid --module-embedding-tsv value: {raw}")
        specs.append((name, path))
    return specs


def _parse_mn_from_slice(text: str, start: int, end: int) -> Tuple[int, int]:
    alt = 0
    depth = 0
    idx = int(start)
    while idx < int(end) and text[idx] != "/":
        ch = text[idx]
        if "0" <= ch <= "9":
            alt = alt * 10 + (ord(ch) - 48)
        else:
            return (0, 0)
        idx += 1
    if idx >= int(end) or text[idx] != "/":
        return (0, 0)
    idx += 1
    while idx < int(end):
        ch = text[idx]
        if "0" <= ch <= "9":
            depth = depth * 10 + (ord(ch) - 48)
        else:
            break
        idx += 1
    if alt > depth:
        alt = depth
    return alt, depth


def _sum_sparse_counts_for_keep(rest: str, keep_lookup: Optional[Dict[int, int]]) -> Tuple[float, float]:
    sum_alt = 0.0
    sum_wt = 0.0
    tab_count = 0
    last = 0
    for match in CELL_RE.finditer(rest):
        a, b = match.span()
        tab_count += rest.count("\t", last, a)
        spot_idx = tab_count
        last = b
        if keep_lookup is not None and spot_idx not in keep_lookup:
            continue
        alt, depth = _parse_mn_from_slice(rest, a, b)
        if depth <= 0:
            continue
        sum_alt += float(alt)
        sum_wt += float(max(depth - alt, 0))
    return sum_alt, sum_wt


def _parse_dense_counts_for_keep(
    rest: str,
    *,
    n_spots: int,
    keep_lookup: Optional[Dict[int, int]],
) -> Tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    out_n = int(n_spots) if keep_lookup is None else int(len(keep_lookup))
    ad = np.zeros((out_n,), dtype=np.float32)
    dp = np.zeros((out_n,), dtype=np.float32)
    tab_count = 0
    last = 0
    for match in CELL_RE.finditer(rest):
        a, b = match.span()
        tab_count += rest.count("\t", last, a)
        spot_idx = tab_count
        last = b
        out_idx = spot_idx if keep_lookup is None else keep_lookup.get(spot_idx)
        if out_idx is None or out_idx < 0 or out_idx >= out_n:
            continue
        alt, depth = _parse_mn_from_slice(rest, a, b)
        if depth <= 0:
            continue
        ad[int(out_idx)] = float(alt)
        dp[int(out_idx)] = float(depth)
    return ad, dp


def _scan_vafrank_after_depth_filter(
    *,
    matrix_path: Path,
    keep_spots: Optional[Sequence[str]],
    min_total_dp: float,
    min_covered_frac_dp2: float,
    min_sum_alt: float,
    min_sum_wt: float,
    summary_ratio_min: float,
    output_tsv: Path,
    failed_quality: Optional[Dict[str, str]] = None,
    skip_failed_quality: bool = False,
    jobs: int = 1,
    score_tsv: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Any, np.ndarray, np.ndarray, List[str]]:
    import numpy as np
    import pandas as pd

    from spVarpy.embedregion_filter import normalize_embedregion_cell_name
    from spVarpy.utils import (
        _mitoembed_score_variants,
        _mitoembed_shrink_af,
        detect_pixel_start,
        open_text_maybe_gzip,
    )

    stream = open_text_maybe_gzip(matrix_path)
    close_fn = getattr(stream, "close", None)
    depth_pass_variants: List[str] = []
    depth_pass_ad: List[np.ndarray] = []
    depth_pass_dp: List[np.ndarray] = []
    rows_seen = 0
    depth_pass_seen = 0
    quality_failure_seen = 0
    quality_filter_skipped = 0
    quality_failures = failed_quality or {}
    try:
        iterator = iter(stream)
        try:
            header_line = next(iterator)
        except StopIteration as exc:
            raise ValueError(f"Empty matrix: {matrix_path}") from exc
        header = header_line.rstrip("\n").split("\t")
        pstart = detect_pixel_start(header)
        if pstart >= len(header):
            raise ValueError(f"Matrix has no spot columns: {matrix_path}")
        spot_cols = [str(x).strip() for x in header[pstart:]]
        header_spots_norm = [normalize_embedregion_cell_name(x) for x in spot_cols]
        header_lookup = {spot: i for i, spot in enumerate(header_spots_norm)}
        keep_order = (
            header_spots_norm if keep_spots is None
            else [normalize_embedregion_cell_name(x) for x in keep_spots]
        )
        keep_idx = [header_lookup[spot] for spot in keep_order if spot in header_lookup]
        if not keep_idx:
            raise ValueError(f"No overlapping vafrank scan spots in matrix: {matrix_path}")
        kept_spots = [spot_cols[i] for i in keep_idx]
        keep_lookup = {int(global_i): int(local_i) for local_i, global_i in enumerate(keep_idx)}

        header_lower = [str(x).strip().lower() for x in header]
        if "variation" in header_lower:
            variant_col = header_lower.index("variation")
        elif "vcfvar" in header_lower:
            variant_col = header_lower.index("vcfvar")
        elif pstart > 1:
            variant_col = 1
        else:
            variant_col = 0
        for line in iterator:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", pstart)
            if len(parts) < pstart:
                continue
            variant_id = str(parts[variant_col]).strip() if variant_col < len(parts) else ""
            if variant_id == "":
                continue
            rows_seen += 1
            if variant_failed_quality(variant_id, quality_failures):
                quality_failure_seen += 1
                if bool(skip_failed_quality):
                    quality_filter_skipped += 1
                    continue
            rest = parts[pstart] if len(parts) > pstart else ""
            sum_alt, sum_wt = _sum_sparse_counts_for_keep(rest, keep_lookup)
            total_dp = float(sum_alt + sum_wt)
            summary_ratio = float(sum_alt / total_dp) if total_dp > 0.0 else 0.0
            if not (
                total_dp >= float(min_total_dp)
                and sum_alt > float(min_sum_alt)
                and sum_wt > float(min_sum_wt)
                and summary_ratio >= float(summary_ratio_min)
            ):
                continue
            ad_row, dp_row = _parse_dense_counts_for_keep(
                rest,
                n_spots=len(spot_cols),
                keep_lookup=keep_lookup,
            )
            covered_frac_dp2 = float(np.mean(dp_row >= 2.0)) if dp_row.size > 0 else 0.0
            if covered_frac_dp2 < float(min_covered_frac_dp2):
                continue
            depth_pass_seen += 1
            depth_pass_variants.append(variant_id)
            depth_pass_ad.append(ad_row)
            depth_pass_dp.append(dp_row)
    finally:
        if callable(close_fn):
            close_fn()
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    pass_ad = np.empty((0, len(kept_spots)), dtype=np.float32)
    pass_dp = np.empty((0, len(kept_spots)), dtype=np.float32)
    if depth_pass_variants:
        score_tsv = score_tsv if score_tsv is not None else vafrank_score_tsv_path(output_tsv)
        ad_mat = np.stack(depth_pass_ad, axis=0).astype(np.float32, copy=False)
        dp_mat = np.stack(depth_pass_dp, axis=0).astype(np.float32, copy=False)
        af_mat = _mitoembed_shrink_af(ad_mat, dp_mat)
        scored = _mitoembed_score_variants(
            variants=depth_pass_variants,
            ad=ad_mat,
            dp=dp_mat,
            af=af_mat,
            score_mode="vafrank",
            min_mean_dp=0.0,
            min_covered_frac=float(min_covered_frac_dp2),
            carrier_min_af=0.05,
            carrier_min_ad=2.0,
            drop_duplicate_positions=False,
            min_total_dp=float(min_total_dp),
            min_sum_alt=float(min_sum_alt),
            min_sum_wt=float(min_sum_wt),
            summary_ratio_min=float(summary_ratio_min),
            jobs=max(1, int(jobs)),
            score_tsv=score_tsv,
        )
        if scored.empty:
            out_df = pd.DataFrame()
        else:
            scored = scored.copy()
            out_df = scored.copy()
            if not out_df.empty:
                variant_to_depth_i = {str(v): i for i, v in enumerate(depth_pass_variants)}
                pass_idx = [variant_to_depth_i[str(v)] for v in out_df["variant"].astype(str).tolist()]
                pass_ad = ad_mat[pass_idx].astype(np.float32, copy=False)
                pass_dp = dp_mat[pass_idx].astype(np.float32, copy=False)
    else:
        out_df = pd.DataFrame()
    if out_df.empty:
        out_df = pd.DataFrame(
            columns=[
                "rank",
                "variant",
                "position",
                "vafrank_score",
                "vafrank_zscore",
                "vafrank_distance",
                "sum_alt",
                "sum_wt",
                "sum_depth",
                "covered_frac_dp2",
            ]
        )
    out_df.to_csv(output_tsv, sep="\t", index=False, compression="gzip")
    summary = {
        "rows_seen": int(rows_seen),
        "quality_failure_rows": int(quality_failure_seen),
        "quality_filter_skipped": int(quality_filter_skipped),
        "depth_pass_rows": int(depth_pass_seen),
        "vafrank_pass_rows": int(out_df.shape[0]),
        "output_tsv": str(output_tsv),
        "score_tsv": None if score_tsv is None else str(score_tsv),
        "jobs": int(max(1, int(jobs))),
    }
    return summary, out_df.copy(), pass_ad, pass_dp, kept_spots


def run_vafrank_sidecar(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    sample_id: str,
    var_mat_gz: Path,
    spot_names: Optional[Sequence[str]] = None,
    embedding_tsv_out: Optional[Path] = None,
) -> Dict[str, Any]:
    import numpy as np
    import pandas as pd

    from spVarpy.allEvtree import is_mt_variant
    from spVarpy.embedregion_filter import normalize_embedregion_cell_name
    from spVarpy.utils import (
        _mitoembed_build_centered_af_representation,
        _mitoembed_shrink_af,
    )

    keep_cells = None if spot_names is None else [normalize_embedregion_cell_name(x) for x in spot_names]
    quality_failures = load_variant_quality_failures(args.variant_quality_tsv)
    annotation_failures = load_variant_annotation_failures(args.annotated_vcf)
    failed_quality = merge_variant_failure_maps(quality_failures, annotation_failures)
    if quality_failures:
        print(
            f"[INFO] vafrank RNA variant quality failures loaded={len(quality_failures)} "
            f"from {args.variant_quality_tsv}"
        )
    if annotation_failures:
        print(
            f"[INFO] vafrank SNP/RNA-edit annotation failures loaded={len(annotation_failures)} "
            f"from {args.annotated_vcf}"
        )
    if failed_quality:
        print(f"[INFO] vafrank total variant exclusions loaded={len(failed_quality)}")
    candidate_top_n = max(1, int(args.vafrank_candidate_top_n))
    embedding_top_n = max(1, int(args.vafrank_embedding_top_n))
    score_tsv = out_dir / f"{sample_id}_vafrank_scores.tsv"
    mm_score_tsv = out_dir / f"{sample_id}_vafrank_mm_scores.tsv"

    vaf_embedding_tsv = embedding_tsv_out if embedding_tsv_out is not None else out_dir / f"{sample_id}_vafrank_embedding.tsv"
    vaf_manifest_tsv = out_dir / f"{sample_id}_vafrank_top_variants.tsv.gz"
    vaf_raw_candidate_tsv = (
        Path(args.vafrank_raw_candidates_out).resolve()
        if args.vafrank_raw_candidates_out
        else out_dir / f"{sample_id}_vafrank_raw_top{candidate_top_n}_variants.tsv.gz"
    )
    vaf_genome_scan_tsv = out_dir / f"{sample_id}_vafrank_genome_scan.tsv.gz"
    vaf_summary_json = out_dir / f"{sample_id}_vafrank_summary.json"

    # Apply the same gates and scoring to every chromosome in one scan.
    thresholds = {
        "min_total_dp": defaults.VAFRANK_MIN_TOTAL_DP,
        "min_covered_frac_dp2": defaults.VAFRANK_MIN_COVERED_FRAC,
        "min_sum_alt": defaults.VAFRANK_MIN_SUM_ALT,
        "min_sum_wt": defaults.VAFRANK_MIN_SUM_WT,
        "summary_ratio_min": defaults.VAFRANK_MIN_SUMMARY_VAF,
    }
    scan_summary, ranked, ad, dp, kept_spots = _scan_vafrank_after_depth_filter(
        matrix_path=var_mat_gz,
        keep_spots=keep_cells,
        **thresholds,
        output_tsv=vaf_genome_scan_tsv,
        failed_quality=failed_quality,
        skip_failed_quality=False,
        jobs=max(1, int(args.threads)),
        score_tsv=score_tsv,
    )
    mt_mask = ranked["variant"].map(is_mt_variant).to_numpy(dtype=bool)
    selected_stats = ranked.loc[mt_mask].copy()
    genome_pass_df = ranked.loc[~mt_mask].copy()
    mt_ad, mt_dp = ad[mt_mask], dp[mt_mask]
    genome_ad, genome_dp = ad[~mt_mask], dp[~mt_mask]
    mt_variant_to_idx = {str(v): i for i, v in enumerate(selected_stats["variant"])}
    mm_ranking = args.mm_ranking
    mm_var_mat_arg = args.mm_var_mat_gz if mm_ranking != "exclude" else None
    mm_var_mat = Path(str(mm_var_mat_arg)).expanduser().resolve() if mm_var_mat_arg else None
    mm_pass_df = pd.DataFrame()
    mm_ad = np.empty((0, len(kept_spots)), dtype=np.float32)
    mm_dp = np.empty((0, len(kept_spots)), dtype=np.float32)
    mm_scan_summary: Dict[str, Any] = {}
    if mm_var_mat is not None and mm_var_mat.is_file():
        mm_scan_tmp = out_dir / f".{sample_id}_vafrank_mm_genome_scan.tmp.tsv.gz"
        mm_scan_summary, mm_pass_df, mm_ad, mm_dp, _ = _scan_vafrank_after_depth_filter(
            matrix_path=mm_var_mat,
            keep_spots=kept_spots,
            **thresholds,
            output_tsv=mm_scan_tmp,
            failed_quality={},
            skip_failed_quality=False,
            jobs=max(1, int(args.threads)),
            score_tsv=mm_score_tsv,
        )
        if not mm_pass_df.empty and "variant" in mm_pass_df.columns:
            mm_pass_df = mm_pass_df.copy()
            mm_pass_df["variant"] = [
                value if str(value).startswith("mm_") else f"mm_{value}"
                for value in mm_pass_df["variant"].astype(str).tolist()
            ]
        try:
            mm_scan_tmp.unlink()
        except FileNotFoundError:
            pass
    scan_frames = []
    genome_scan_df = ranked.copy()
    genome_scan_df["source"] = np.where(mt_mask, "mt", "genome")
    scan_frames.append(genome_scan_df)
    if not mm_pass_df.empty:
        mm_scan_df = mm_pass_df.copy()
        mm_scan_df["source"] = "mm"
        scan_frames.append(mm_scan_df)
    pd.concat(scan_frames, ignore_index=True, sort=False).to_csv(
        vaf_genome_scan_tsv,
        sep="\t",
        index=False,
        compression="gzip",
    )

    genome_variants = (
        genome_pass_df["variant"].astype(str).tolist()
        if not genome_pass_df.empty and "variant" in genome_pass_df.columns
        else []
    )

    mt_manifest = selected_stats.copy()
    mt_manifest["source"] = "mt"
    mt_manifest["_source_idx"] = np.arange(mt_manifest.shape[0], dtype=int)
    manifest_frames = [mt_manifest]
    if not genome_pass_df.empty:
        genome_manifest = genome_pass_df.copy()
        genome_manifest["source"] = "genome"
        genome_manifest["_source_idx"] = np.arange(genome_manifest.shape[0], dtype=int)
        manifest_frames.append(genome_manifest)
    if not mm_pass_df.empty:
        mm_manifest = mm_pass_df.copy()
        mm_manifest["source"] = "mm"
        mm_manifest["_source_idx"] = np.arange(mm_manifest.shape[0], dtype=int)
        manifest_frames.append(mm_manifest)
    seed_union_top_n = max(5, embedding_top_n)
    combined_manifest = rank_vafrank_manifest(
        pd.concat(manifest_frames, ignore_index=True, sort=False).sort_values("rank", kind="mergesort"),
        mm_ranking,
    )
    raw_rank_lookup: Dict[str, int] = {}
    for _, row in combined_manifest.iterrows():
        raw_rank_lookup.setdefault(str(row["variant"]), int(row["_raw_vafrank_rank"]))
    raw_top_candidate_manifest = combined_manifest.loc[
        combined_manifest["_raw_vafrank_rank"] <= candidate_top_n
    ].copy()
    # Preserve the original full ranking for QC top-up; no matrix rescan/reranking.
    full_manifest = combined_manifest.rename(columns={"_raw_vafrank_rank": "vafrank_rank"})
    full_manifest.loc[:, ["vafrank_rank", "variant", "source", "vafrank_score", "mm_ranking"]].to_csv(
        out_dir / f"{sample_id}_vafrank_raw_ranked_variants.tsv.gz",
        sep="\t", index=False, compression="gzip",
    )
    raw_top_candidate_manifest.insert(
        0,
        "vafrank_rank",
        raw_top_candidate_manifest["_raw_vafrank_rank"].astype(int).to_numpy(),
    )
    raw_count_cache = vafrank_raw_count_cache_path(out_dir, sample_id, candidate_top_n)
    raw_count_cache_rows = _save_vafrank_raw_count_cache(
        cache_path=raw_count_cache,
        manifest=full_manifest.loc[
            full_manifest["vafrank_rank"] <= max(candidate_top_n, seed_union_top_n)
        ].drop_duplicates("variant"),
        spot_names=kept_spots,
        mt_ad=mt_ad,
        mt_dp=mt_dp,
        genome_ad=genome_ad,
        genome_dp=genome_dp,
        mm_ad=mm_ad,
        mm_dp=mm_dp,
        mt_variant_to_idx=mt_variant_to_idx,
    )
    raw_top_candidate_manifest = raw_top_candidate_manifest.drop(columns=["_source_idx"], errors="ignore")
    raw_top_candidate_manifest = raw_top_candidate_manifest.loc[
        :,
        [
            "vafrank_rank",
            "variant",
            "source",
            "vafrank_score",
            "mm_ranking",
        ],
    ]
    raw_top_candidate_manifest.to_csv(
        vaf_raw_candidate_tsv,
        sep="\t",
        index=False,
        compression="gzip",
    )
    if bool(args.vafrank_rank_only):
        save_json(
            vaf_summary_json,
            {
                "sample_id": sample_id,
                "mode": "vafrank_rank_only",
                "mm_ranking": mm_ranking,
                "candidate_top_n": int(candidate_top_n),
                "raw_candidates": int(raw_top_candidate_manifest.shape[0]),
                "raw_candidates_tsv": str(vaf_raw_candidate_tsv),
                "raw_count_cache": str(raw_count_cache),
                "raw_count_cache_rows": int(raw_count_cache_rows),
                "genome_scan_tsv": str(vaf_genome_scan_tsv),
                "score_tsv": str(score_tsv),
                "thresholds": thresholds,
                "scan": scan_summary,
            },
        )
        print(f"[INFO] Saved raw vafrank top{candidate_top_n} candidates for QC: {vaf_raw_candidate_tsv}")
        print(f"[INFO] Saved raw vafrank top{candidate_top_n} count cache: {raw_count_cache}")
        return {
            "rank_only": True,
            "raw_candidates": int(raw_top_candidate_manifest.shape[0]),
            "raw_candidates_tsv": str(vaf_raw_candidate_tsv),
            "raw_count_cache": str(raw_count_cache),
        }
    if mm_ranking != "joint":
        combined_manifest = combined_manifest.loc[~combined_manifest["variant"].astype(str).str.startswith("mm_")].copy()
    top_candidate_manifest = combined_manifest.loc[
        combined_manifest["_raw_vafrank_rank"] <= candidate_top_n
    ].copy()
    top_candidate_manifest["failure_reason"] = [
        variant_failure_reason(variant, failed_quality)
        for variant in top_candidate_manifest["variant"].astype(str).tolist()
    ]
    raw_candidate_count = int(top_candidate_manifest.shape[0])
    top_candidate_manifest = top_candidate_manifest.loc[
        top_candidate_manifest["failure_reason"].astype(str).str.strip() == ""
    ].copy()
    raw_embedding_manifest = combined_manifest.head(embedding_top_n).copy()
    seed_union_manifest = combined_manifest.head(seed_union_top_n).copy()
    seed_union_manifest["_raw_vafrank_rank"] = [
        raw_rank_lookup.get(str(variant), candidate_top_n + idx + 1)
        for idx, variant in enumerate(seed_union_manifest["variant"].astype(str).tolist())
    ]
    seed_union_manifest["failure_reason"] = [
        variant_failure_reason(variant, failed_quality)
        for variant in seed_union_manifest["variant"].astype(str).tolist()
    ]
    seed_union_manifest = seed_union_manifest.loc[
        seed_union_manifest["failure_reason"].astype(str).str.strip() == ""
    ].copy()
    present_variants = set(str(x) for x in top_candidate_manifest["variant"].astype(str).tolist())
    seed_union_missing = seed_union_manifest[
        ~seed_union_manifest["variant"].astype(str).isin(present_variants)
    ].copy()
    combined_manifest = pd.concat(
        [top_candidate_manifest, seed_union_missing],
        ignore_index=True,
        sort=False,
    ).sort_values(
        ["_raw_vafrank_rank", "variant"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    combined_manifest.insert(0, "vafrank_rank", combined_manifest["_raw_vafrank_rank"].astype(int).to_numpy())
    # Select embedding features from the same chromosome-independent ranking.
    # QC only filters train/build candidates.
    embedding_manifest = raw_embedding_manifest.copy()
    if embedding_manifest.empty:
        raise SystemExit("No raw vafrank variants are available for embedding.")
    combined_ad_rows = []
    combined_dp_rows = []
    combined_variants = []
    combined_scores = []
    for _, row in embedding_manifest.iterrows():
        variant = str(row["variant"])
        source = str(row.get("source", ""))
        if source == "mt":
            idx = mt_variant_to_idx[variant]
            combined_ad_rows.append(mt_ad[idx])
            combined_dp_rows.append(mt_dp[idx])
        elif source == "mm":
            idx = int(row["_source_idx"])
            combined_ad_rows.append(np.asarray(mm_ad, dtype=np.float32)[idx])
            combined_dp_rows.append(np.asarray(mm_dp, dtype=np.float32)[idx])
        else:
            idx = int(row["_source_idx"])
            combined_ad_rows.append(np.asarray(genome_ad, dtype=np.float32)[idx])
            combined_dp_rows.append(np.asarray(genome_dp, dtype=np.float32)[idx])
        combined_variants.append(variant)
        combined_scores.append(float(row["vafrank_score"]) if pd.notna(row["vafrank_score"]) else 0.0)
    combined_ad = np.stack(combined_ad_rows, axis=0).astype(np.float32, copy=False)
    combined_dp = np.stack(combined_dp_rows, axis=0).astype(np.float32, copy=False)
    combined_scores_arr = np.asarray(combined_scores, dtype=np.float64)
    combined_af = _mitoembed_shrink_af(combined_ad, combined_dp)
    combined_features = _mitoembed_build_centered_af_representation(
        ad=combined_ad,
        dp=combined_dp,
        af=combined_af,
        mean_dp=combined_dp.mean(axis=1),
        top_idx=np.arange(combined_ad.shape[0], dtype=int),
        top_scores=combined_scores_arr,
        tree_variant_weight="score_norm",
    )
    embedding = np.asarray(combined_features, dtype=np.float64)
    emb_df = pd.DataFrame(
        embedding,
        index=pd.Index(kept_spots, name="pixel"),
        columns=[str(x) for x in combined_variants],
    ).reset_index()
    emb_df.to_csv(vaf_embedding_tsv, sep="\t", index=False)

    combined_manifest = combined_manifest.drop(columns=["_source_idx"], errors="ignore")
    combined_manifest["selected"] = True
    embedding_variant_set = set(str(x) for x in embedding_manifest["variant"].astype(str).tolist())
    combined_manifest["used_for_vafrank_embedding"] = combined_manifest["variant"].astype(str).isin(embedding_variant_set)
    combined_manifest = combined_manifest.loc[
        :,
        [
            "vafrank_rank",
            "variant",
            "source",
            "vafrank_score",
            "used_for_vafrank_embedding",
        ],
    ]
    combined_manifest.to_csv(
        vaf_manifest_tsv,
        sep="\t",
        index=False,
        compression="gzip",
    )

    summary = {
        "sample_id": sample_id,
        "mode": "vafrank",
        "var_mat_gz": str(var_mat_gz),
        "candidate_top_n": int(candidate_top_n),
        "candidate_raw_top_n_seen": int(raw_candidate_count),
        "candidate_after_exclusion_count": int(top_candidate_manifest.shape[0]),
        "embedding_top_n": int(embedding_top_n),
        "final_top_n": int(combined_manifest.shape[0]),
        "score_mode": "vafrank",
        "embedding_tsv": str(vaf_embedding_tsv),
        "top_variants_tsv": str(vaf_manifest_tsv),
        "raw_top_variants_tsv": str(vaf_raw_candidate_tsv),
        "genome_scan_tsv": str(vaf_genome_scan_tsv),
        "score_tsv": str(score_tsv),
        "mm_score_tsv": None if mm_pass_df.empty else str(mm_score_tsv),
        "mm_var_mat_gz": None if mm_var_mat is None else str(mm_var_mat),
        "mt_selected_count": int(len(selected_stats)),
        "genome_scan_count": int(len(genome_variants)),
        "mm_scan_count": int(mm_pass_df.shape[0]),
        "embedding_feature_count": int(len(combined_variants)),
        "variant_quality_tsv": args.variant_quality_tsv,
        "annotated_vcf": args.annotated_vcf,
        "variant_quality_failures": int(len(quality_failures)),
        "variant_annotation_failures": int(len(annotation_failures)),
        "variant_total_exclusions": int(len(failed_quality)),
        "threads": int(max(1, int(args.threads))),
        "thresholds": thresholds,
        "scan": scan_summary,
        "mm_scan": mm_scan_summary,
    }
    save_json(vaf_summary_json, summary)
    print(f"[INFO] Saved vafrank embedding TSV: {vaf_embedding_tsv}")
    print(f"[INFO] Saved vafrank top-variants TSV: {vaf_manifest_tsv}")
    print(f"[INFO] Saved vafrank genome scan TSV: {vaf_genome_scan_tsv}")
    print(f"[INFO] Saved vafrank summary JSON: {vaf_summary_json}")
    return summary


def vafrank_raw_count_cache_path(out_dir: Path, sample_id: str, top_n: int = defaults.ADMISSION_FROM_TOP_N_PER_RANKING) -> Path:
    return out_dir / f"{sample_id}_vafrank_raw_top{top_n}_counts.npz"


def _save_vafrank_raw_count_cache(
    *,
    cache_path: Path,
    manifest: Any,
    spot_names: Sequence[str],
    mt_ad: Any,
    mt_dp: Any,
    genome_ad: Any,
    genome_dp: Any,
    mm_ad: Any,
    mm_dp: Any,
    mt_variant_to_idx: Dict[str, int],
) -> int:
    import numpy as np

    variants = []
    sources = []
    ranks = []
    scores = []
    ad_rows = []
    dp_rows = []
    for _, row in manifest.iterrows():
        variant = str(row.get("variant", ""))
        source = str(row.get("source", "")).lower()
        if source == "mt":
            idx = mt_variant_to_idx.get(variant)
            if idx is None:
                continue
            ad_row = np.asarray(mt_ad, dtype=np.float32)[idx]
            dp_row = np.asarray(mt_dp, dtype=np.float32)[idx]
        elif source == "mm":
            idx = int(row.get("_source_idx"))
            ad_row = np.asarray(mm_ad, dtype=np.float32)[idx]
            dp_row = np.asarray(mm_dp, dtype=np.float32)[idx]
        else:
            idx = int(row.get("_source_idx"))
            ad_row = np.asarray(genome_ad, dtype=np.float32)[idx]
            dp_row = np.asarray(genome_dp, dtype=np.float32)[idx]
        variants.append(variant)
        sources.append(source)
        ranks.append(int(row.get("vafrank_rank")))
        scores.append(float(row.get("vafrank_score")))
        ad_rows.append(ad_row)
        dp_rows.append(dp_row)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if ad_rows:
        ad = np.stack(ad_rows, axis=0).astype(np.float32, copy=False)
        dp = np.stack(dp_rows, axis=0).astype(np.float32, copy=False)
    else:
        ad = np.empty((0, len(spot_names)), dtype=np.float32)
        dp = np.empty((0, len(spot_names)), dtype=np.float32)
    np.savez_compressed(
        cache_path,
        variants=np.asarray(variants, dtype=str),
        sources=np.asarray(sources, dtype=str),
        ranks=np.asarray(ranks, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float64),
        spots=np.asarray(list(spot_names), dtype=str),
        ad=ad,
        dp=dp,
    )
    return len(variants)


def _load_vafrank_raw_count_cache(
    *,
    cache_path: Path,
    variants: Sequence[str],
) -> Optional[Tuple[List[str], Dict[str, Tuple[Any, Any]]]]:
    import numpy as np

    if not cache_path.is_file():
        return None
    wanted = set(str(v) for v in variants)
    with np.load(cache_path, allow_pickle=False) as data:
        cache_variants = [str(x) for x in data["variants"].tolist()]
        spots = [str(x) for x in data["spots"].tolist()]
        ad = np.asarray(data["ad"], dtype=np.float32)
        dp = np.asarray(data["dp"], dtype=np.float32)
    found: Dict[str, Tuple[Any, Any]] = {}
    for idx, variant in enumerate(cache_variants):
        if variant in wanted:
            found[variant] = (ad[idx], dp[idx])
    return spots, found


def run_vafrank_reuse_raw_candidates(args: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd

    from spVarpy.utils import _mitoembed_build_centered_af_representation, _mitoembed_shrink_af

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_id = str(args.sample_id)
    raw_candidates = Path(args.vafrank_reuse_raw_candidates).resolve()
    if not raw_candidates.exists():
        raise FileNotFoundError(f"Missing raw vafrank candidates: {raw_candidates}")
    embedding_tsv_out = (
        Path(args.embedding_tsv_out).resolve()
        if args.embedding_tsv_out
        else (out_dir / f"{sample_id}_vafrank_embedding.tsv").resolve()
    )
    vaf_manifest_tsv = out_dir / f"{sample_id}_vafrank_top_variants.tsv.gz"
    vaf_summary_json = out_dir / f"{sample_id}_vafrank_summary.json"
    vaf_genome_scan_tsv = out_dir / f"{sample_id}_vafrank_genome_scan.tsv.gz"
    candidate_top_n = max(1, int(args.vafrank_candidate_top_n))
    raw_count_cache = (Path(args.vafrank_raw_count_cache) if args.vafrank_raw_count_cache
                       else vafrank_raw_count_cache_path(out_dir, sample_id, candidate_top_n))
    raw_df = pd.read_csv(raw_candidates, sep="\t", low_memory=False)
    required = {"vafrank_rank", "variant", "source", "vafrank_score"}
    missing = required - set(raw_df.columns)
    if missing:
        raise SystemExit(f"Raw vafrank candidates missing columns: {sorted(missing)}")
    raw_df = raw_df.copy()
    raw_df["variant"] = raw_df["variant"].astype(str)
    raw_df["source"] = raw_df["source"].astype(str).str.strip()
    raw_df["vafrank_rank"] = pd.to_numeric(raw_df["vafrank_rank"], errors="coerce")
    raw_df["vafrank_score"] = pd.to_numeric(raw_df["vafrank_score"], errors="coerce")
    raw_df = raw_df.loc[
        raw_df["vafrank_rank"].notna()
        & raw_df["vafrank_score"].notna()
        & raw_df["variant"].astype(str).str.len().gt(0)
    ].copy()
    raw_df["vafrank_rank"] = raw_df["vafrank_rank"].astype(int)
    mm_ranking = args.mm_ranking
    validate_rank_scope(raw_df.to_dict("records"), mm_ranking, raw_candidates)
    if mm_ranking != "joint":
        raw_df = raw_df.loc[~raw_df.apply(is_mm_variant, axis=1)].copy()
    raw_df = raw_df.sort_values(["vafrank_rank", "variant"], kind="mergesort").reset_index(drop=True)

    annotated_vcf = args.annotated_vcf
    if annotated_vcf and not Path(annotated_vcf).is_file():
        raise SystemExit(f"Missing annotated VCF for VAF candidate filtering: {annotated_vcf}")
    quality_failures = load_variant_quality_failures(args.variant_quality_tsv)
    annotation_failures = load_variant_annotation_failures(args.annotated_vcf)
    failed_quality = merge_variant_failure_maps(quality_failures, annotation_failures)
    if quality_failures:
        print(
            f"[INFO] reuse raw vafrank RNA variant quality failures loaded={len(quality_failures)} "
            f"from {args.variant_quality_tsv}"
        )
    if annotation_failures:
        print(
            f"[INFO] reuse raw vafrank SNP/RNA-edit annotation failures loaded={len(annotation_failures)} "
            f"from {args.annotated_vcf}"
        )
    if failed_quality:
        print(f"[INFO] reuse raw vafrank total variant exclusions loaded={len(failed_quality)}")
    embedding_top_n = max(1, int(args.vafrank_embedding_top_n))
    raw_embedding_manifest = raw_df.head(embedding_top_n).copy()
    if raw_embedding_manifest.empty:
        raise SystemExit("No raw vafrank variants are available for embedding.")
    top_candidate_manifest = raw_df.loc[raw_df["vafrank_rank"] <= candidate_top_n].copy()
    # Annotation identity is shared; read-QC provenance is not shared with MM.
    top_candidate_manifest["failure_reason"] = [
        ";".join(filter(None, (
            variant_failure_reason(variant.removeprefix("mm_"), annotation_failures),
            variant_failure_reason(variant, quality_failures),
        )))
        for variant in top_candidate_manifest["variant"].astype(str).tolist()
    ]
    raw_candidate_count = int(top_candidate_manifest.shape[0])
    top_candidate_manifest = top_candidate_manifest.loc[
        top_candidate_manifest["failure_reason"].astype(str).str.strip() == ""
    ].copy()
    if top_candidate_manifest.empty:
        raise SystemExit("No raw vafrank candidates remain after RNA variant QC.")
    if args.require_qc:
        evidence = load_variant_quality_evidence(args.variant_quality_tsv)
        missing_qc = [
            str(row.variant) for row in top_candidate_manifest.itertuples(index=False)
            if not (str(row.variant).startswith("mm_") or str(row.source).lower() in {"mm", "multimapping"})
            and variant_quality_key(row.variant) not in evidence
        ]
        if missing_qc:
            raise SystemExit(
                f"RNA QC is required but {len(missing_qc)} VAF candidates lack completed QC; "
                f"run encode varqc for the fixed candidate union. Examples: {missing_qc[:5]}"
            )
    # Select embedding features from the same chromosome-independent ranking.
    # QC only filters train/build candidates.
    embedding_manifest = raw_embedding_manifest.copy()
    embedding_variants = embedding_manifest["variant"].astype(str).tolist()
    cache_loaded = _load_vafrank_raw_count_cache(
        cache_path=raw_count_cache,
        variants=embedding_variants,
    )
    if cache_loaded is None:
        raise FileNotFoundError(f"Missing raw vafrank count cache: {raw_count_cache}")
    output_spots, cache_counts = cache_loaded
    cache_hit_count = len(cache_counts)
    missing_cache = [variant for variant in embedding_variants if variant not in cache_counts]
    if missing_cache:
        raise SystemExit(
            f"Raw vafrank count cache is incomplete: "
            f"{cache_hit_count}/{len(embedding_variants)} embedding variants found. "
            f"Missing examples: {missing_cache[:5]}"
        )
    print(f"[INFO] Loaded raw vafrank count cache: {raw_count_cache}")

    combined_ad_rows = []
    combined_dp_rows = []
    combined_variants = []
    combined_scores = []
    missing_counts = []
    for row in embedding_manifest.itertuples(index=False):
        variant = str(getattr(row, "variant"))
        pair = cache_counts.get(variant)
        if pair is None:
            missing_counts.append(variant)
            continue
        ad, dp = pair
        combined_ad_rows.append(ad)
        combined_dp_rows.append(dp)
        combined_variants.append(variant)
        combined_scores.append(float(getattr(row, "vafrank_score")))
    if not combined_ad_rows:
        raise SystemExit(
            "No raw vafrank embedding variants had cached read counts. "
            f"Missing examples: {missing_counts[:5]}"
        )
    if missing_counts:
        raise SystemExit(
            f"Raw vafrank count cache is missing embedding variants: "
            f"{len(missing_counts)}. Missing examples: {missing_counts[:5]}"
        )
    combined_ad = np.stack(combined_ad_rows, axis=0).astype(np.float32, copy=False)
    combined_dp = np.stack(combined_dp_rows, axis=0).astype(np.float32, copy=False)
    combined_af = _mitoembed_shrink_af(combined_ad, combined_dp)
    combined_features = _mitoembed_build_centered_af_representation(
        ad=combined_ad,
        dp=combined_dp,
        af=combined_af,
        mean_dp=combined_dp.mean(axis=1),
        top_idx=np.arange(combined_ad.shape[0], dtype=int),
        top_scores=np.asarray(combined_scores, dtype=np.float64),
        tree_variant_weight="score_norm",
    )
    emb_df = pd.DataFrame(
        np.asarray(combined_features, dtype=np.float64),
        index=pd.Index(output_spots, name="pixel"),
        columns=[str(x) for x in combined_variants],
    ).reset_index()
    embedding_tsv_out.parent.mkdir(parents=True, exist_ok=True)
    emb_df.to_csv(embedding_tsv_out, sep="\t", index=False)

    out_manifest = top_candidate_manifest.copy()
    out_manifest["used_for_vafrank_embedding"] = out_manifest["variant"].astype(str).isin(set(combined_variants))
    out_manifest = out_manifest.loc[
        :,
        [
            "vafrank_rank",
            "variant",
            "source",
            "vafrank_score",
            "used_for_vafrank_embedding",
        ],
    ]
    out_manifest.to_csv(vaf_manifest_tsv, sep="\t", index=False, compression="gzip")

    source_counts = out_manifest["source"].astype(str).value_counts().to_dict()
    summary = {
        "sample_id": sample_id,
        "mode": "vafrank_reuse_raw_candidates",
        "var_mat_gz": args.var_mat_gz,
        "raw_top_variants_tsv": str(raw_candidates),
        "raw_count_cache": str(raw_count_cache),
        "raw_count_cache_hit_count": int(cache_hit_count),
        "top_variants_tsv": str(vaf_manifest_tsv),
        "embedding_tsv": str(embedding_tsv_out),
        "genome_scan_tsv": str(vaf_genome_scan_tsv) if vaf_genome_scan_tsv.exists() else None,
        "candidate_top_n": int(candidate_top_n),
        "candidate_raw_top_n_seen": int(raw_candidate_count),
        "candidate_after_exclusion_count": int(out_manifest.shape[0]),
        "embedding_top_n": int(embedding_top_n),
        "embedding_feature_count": int(len(combined_variants)),
        "source_counts": source_counts,
        "variant_quality_tsv": args.variant_quality_tsv,
        "annotated_vcf": args.annotated_vcf,
        "variant_quality_failures": int(len(quality_failures)),
        "variant_annotation_failures": int(len(annotation_failures)),
        "variant_total_exclusions": int(len(failed_quality)),
        "threads": int(max(1, int(args.threads))),
    }
    save_json(vaf_summary_json, summary)
    print(f"[INFO] Reused raw vafrank candidates after QC: {raw_candidates}")
    print(f"[INFO] Saved vafrank embedding TSV: {embedding_tsv_out}")
    print(f"[INFO] Saved vafrank top-variants TSV: {vaf_manifest_tsv}")
    print(f"[INFO] Saved vafrank summary JSON: {vaf_summary_json}")


def run_vafrank_only_embedding(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_id = str(args.sample_id)
    embedding_tsv_out = (
        Path(args.embedding_tsv_out).resolve()
        if args.embedding_tsv_out
        else (out_dir / f"{sample_id}_vafrank_embedding.tsv").resolve()
    )
    print(f"[INFO] output_dir={out_dir}")
    print(f"[INFO] sample_id={sample_id}")
    print("[INFO] Build the VAF embedding directly from VAF splits.")
    if args.vafrank_reuse_raw_candidates:
        run_vafrank_reuse_raw_candidates(args)
        return
    var_mat_gz = Path(args.var_mat_gz).resolve() if args.var_mat_gz else None
    if var_mat_gz is None:
        raise SystemExit("VAF embedding requires --var-mat-gz.")
    if not var_mat_gz.exists():
        raise FileNotFoundError(f"Missing required file: {var_mat_gz}")
    run_vafrank_sidecar(
        args,
        out_dir=out_dir,
        sample_id=sample_id,
        var_mat_gz=var_mat_gz,
        spot_names=None,
        embedding_tsv_out=embedding_tsv_out,
    )


def to_jsonable(obj: Any) -> Any:
    import numpy as _np

    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (_np.integer, _np.int32, _np.int64)):
        return int(obj)
    if isinstance(obj, (_np.floating, _np.float32, _np.float64)):
        return float(obj)
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wt") as f:
        json.dump(to_jsonable(data), f, indent=2, sort_keys=True)


def subsample_indices(
    n: int,
    max_n: Optional[int] = None,
    seed: int = 0,
    max_points: Optional[int] = None,
) -> np.ndarray:
    # Backward-compatible: accept either max_n or max_points.
    if max_points is not None:
        max_keep = int(max_points)
    elif max_n is not None:
        max_keep = int(max_n)
    else:
        raise ValueError("subsample_indices requires max_n or max_points.")
    if max_keep <= 0:
        raise ValueError(f"max_n/max_points must be > 0, got {max_keep}")
    if n <= max_keep:
        return np.arange(n)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=max_keep, replace=False))


def save_loss_plot(losses: np.ndarray, out_path: Path, sample_id: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(losses, linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss - {sample_id}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Automated starTrak embedding with rich debug outputs."
    )

    ap.add_argument("--output-dir", default=None, help="Output directory.")
    ap.add_argument(
        "--spot-meta-tsv",
        default=None,
        help="Spot meta TSV; requires a spot/pixel column, with optional spatial and tumor columns.",
    )
    ap.add_argument("--patho-img", default=None, help="Pathology image path.")
    ap.add_argument(
        "--exp-mat",
        default=None,
        help="Expression count matrix TSV(.gz); supports spot-by-gene, gene-by-spot, or obs/var/value triplet format.",
    )
    ap.add_argument(
        "--exclude-mitoembed",
        "--exclude_mitoembed",
        dest="exclude_mitoembed",
        action="store_true",
        help="Skip the vafrank sidecar embedding.",
    )
    ap.add_argument(
        "--mutation-guided-embedding",
        action="store_true",
        help=(
            "Enable the legacy mutation-guided input assembly path. "
            "The selected --encoder4encode controls how mutation profiles are used."
        ),
    )
    ap.add_argument(
        "--expression-pca-hvg",
        type=int,
        default=defaults.EXPRESSION_N_HVG,
        help="Highly variable genes retained by expression-only PCA. Default: %(default)s.",
    )
    ap.add_argument(
        "--expression-pca-variance-target",
        type=float,
        default=defaults.EXPRESSION_VARIANCE_TARGET,
        help="Cumulative variance target for expression-only PCA. Default: %(default)s.",
    )
    ap.add_argument(
        "--expression-pca-max-pcs",
        type=int,
        default=defaults.EXPRESSION_MAX_PCS,
        help="Maximum expression PCs written to the default embedding. Default: %(default)s.",
    )
    ap.add_argument(
        "--expression-pca-basis-pcs",
        type=int,
        default=defaults.EXPRESSION_BASIS_PCS,
        help="Maximum PCA basis fitted before dynamic truncation. Default: %(default)s.",
    )

    ap.add_argument(
        "--somatic-file",
        default=None,
        help="Somatic matrix path. Default: <output-dir>/somatic.mat.gz",
    )
    ap.add_argument(
        "--somatic-weight-tsv",
        default=None,
        help="Optional TSV with variant_id and weight columns used to initialize somatic loss weights.",
    )
    ap.add_argument(
        "--module-embedding-tsv",
        action="append",
        default=[],
        help="Optional module embedding TSV as name=path; can be repeated and fused with other modalities.",
    )
    ap.add_argument(
        "--var-mat-gz",
        default=None,
        help="Raw var-matrix TSV(.gz); required for vafrank outputs.",
    )
    ap.add_argument(
        "--mm-var-mat-gz",
        default=None,
        help="Optional multiple-mapping var-matrix TSV(.gz); vafrank ranks its variants with mm_ prefixes.",
    )
    ap.add_argument(
        "--variant-quality-tsv",
        default=None,
        help="Optional RNA variant quality TSV; status != PASS variants are excluded from vafrank.",
    )
    ap.add_argument(
        "--annotated-vcf",
        default=None,
        help="Optional varanno annotated VCF(.gz); SNP/RNA-edit variants are excluded from vafrank train inputs.",
    )
    ap.add_argument("--require-qc", action="store_true", help="Require completed read-QC evidence for training candidates.")

    ap.add_argument("--sample-id", default=defaults.SAMPLE_ID, help="Sample id.")
    ap.add_argument(
        "--embedding-tsv-out",
        default=None,
        help="Embedding TSV output path. Default: <output-dir>/<sample-id>_RNA_embedding.tsv",
    )

    ap.add_argument("--device", default=defaults.TRAIN_DEVICE, help="Training device: auto, cuda, mps, or cpu. auto checks cuda, then mps, then cpu.")
    ap.add_argument("--seed", type=int, default=defaults.env_seed(), help="Random seed.")
    ap.add_argument(
        "--threads",
        "--jobs",
        dest="threads",
        type=int,
        default=defaults.STANDALONE_THREADS,
        help="CPU workers for vafrank permutation scoring.",
    )
    ap.add_argument(
        "--vafrank-embedding-top-n",
        type=int,
        default=defaults.VAFRANK_EMBEDDING_TOP_N,
        help="Top variants across chromosomes used as vafrank embedding features. Default: %(default)s.",
    )
    ap.add_argument(
        "--vafrank-rank-only",
        action="store_true",
        help="Rank vafrank candidates and write raw top-N for QC without building the embedding.",
    )
    ap.add_argument("--vafrank-candidate-top-n", type=int, default=defaults.ADMISSION_FROM_TOP_N_PER_RANKING,
                    help="Raw candidates per ranking scope for QC; default: %(default)s.")
    ap.add_argument("--vafrank-raw-count-cache", default=None,
                    help="Original rank-pass count cache, reused when the QC prefix expands.")
    ap.add_argument("--mm-ranking", choices=("exclude", "separate", "joint"), default="separate",
                    help="Keep MM ranks/quotas independent unless multi_mapping4lineage requests joint ranking.")
    ap.add_argument(
        "--vafrank-raw-candidates-out",
        default=None,
        help="Output TSV(.gz) for raw vafrank top-N candidates used by RNA variant QC.",
    )
    ap.add_argument(
        "--vafrank-reuse-raw-candidates",
        default=None,
        help="Reuse an existing raw vafrank top-N TSV after QC instead of recomputing vafrank scores.",
    )
    ap.add_argument("--emb-dim", type=int, default=defaults.EMBEDDING_DIM)
    ap.add_argument("--lr", type=float, default=defaults.TRAIN_EMBEDDING_LR)
    ap.add_argument(
        "--max-grad-norm",
        type=float,
        default=defaults.TRAIN_EMBEDDING_MAX_GRAD_NORM,
        help="Clip the total embedding gradient norm to this value; <=0 disables clipping.",
    )
    ap.add_argument("--encoder4encode", choices=("fusion", "multiview", "multiview_mut"), default=defaults.ENCODER4ENCODE,
                    help="ED fusion, a continuous-view autoencoder, or an autoencoder with selected ALT/depth counts. Default: %(default)s.")
    ap.add_argument("--ed-normalization4encode", dest="ed_normalization", choices=("euclidean_diameter", "max_axis_span"), default=defaults.ED_NORMALIZATION)
    ap.add_argument("--max-epochs", type=int, default=defaults.TRAIN_MAX_ITER)
    ap.add_argument("--log-every", type=int, default=defaults.TRAIN_LOG_EVERY)
    ap.add_argument("--lambda-pos", type=float, default=defaults.TRAIN_LAMBDA_POS)
    ap.add_argument("--lambda-residual", type=float, default=defaults.TRAIN_LAMBDA_RESIDUAL)
    ap.add_argument("--skip-eval", action="store_true", help="Skip embedding evaluation.")
    ap.add_argument(
        "--eval-method",
        default="kmeans",
        choices=["kmeans", "agglom_on_distance"],
        help="Evaluation clustering method.",
    )
    ap.add_argument("--eval-k-min", type=int, default=2)
    ap.add_argument("--eval-k-max", type=int, default=15)
    ap.add_argument("--eval-out-subdir", default="embedding_eval")

    args = ap.parse_args()

    missing = []
    required = ["output_dir"]
    vafrank_only = bool(args.vafrank_rank_only or args.vafrank_reuse_raw_candidates)
    if vafrank_only:
        if not args.vafrank_reuse_raw_candidates:
            required.append("var_mat_gz")
    elif bool(args.mutation_guided_embedding):
        if not bool(args.exclude_mitoembed):
            required.append("var_mat_gz")
        required.append("spot_meta_tsv")
    for k in required:
        if getattr(args, k) is None:
            missing.append(k)
    if missing:
        raise SystemExit(f"Missing required arguments: {', '.join(missing)}")
    return args


def main() -> None:
    args = parse_args()

    if args.vafrank_rank_only or args.vafrank_reuse_raw_candidates:
        run_vafrank_only_embedding(args)
        return
    if args.exp_mat is None and args.spot_meta_tsv is None:
        raise SystemExit(
            "Embedding requires expression or spatial inputs; use --encoder4encode multiview_mut "
            "to include mutation features alongside those inputs."
        )
    if args.exp_mat is None and args.mutation_guided_embedding:
        raise SystemExit("The legacy --mutation-guided-embedding input mode requires --exp-mat; "
                         "omit that flag to use the selected encoder with spatial/image inputs.")
    if not bool(args.mutation_guided_embedding):
        run_default_nonmutation_embedding(args)
        return
    global plt
    global np
    global pd
    global AnnData

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore
    from anndata import AnnData  # type: ignore

    # Lazy import to keep --help lightweight and avoid heavy runtime init
    from spVarpy import PhyloEmbedder
    from spVarpy.adjacency import plot_image_pixel_alignment
    from spVarpy.evaluation import evaluate_embedding
    from spVarpy.modalities import ModalitySpec
    from spVarpy.model import ModelConfig
    from spVarpy.trainer import TrainConfig
    from spVarpy.utils import load_rgb_image, sample_image_rgb_features
    from spVarpy.variants import BootstrapConfig

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_id = str(args.sample_id)
    module_embedding_specs = [
        (name, Path(path).expanduser().resolve())
        for name, path in parse_module_embedding_specs(args.module_embedding_tsv)
    ]
    uses_spatial_inputs = not module_embedding_specs
    spot_meta_tsv = Path(args.spot_meta_tsv).resolve() if args.spot_meta_tsv else None
    patho_img = Path(args.patho_img).resolve() if args.patho_img else None
    exp_mat = Path(args.exp_mat).resolve()
    var_mat_gz = Path(args.var_mat_gz).resolve() if args.var_mat_gz else None

    somatic_file = (
        Path(args.somatic_file).resolve()
        if args.somatic_file
        else (out_dir / "somatic.mat.gz").resolve()
    )
    somatic_weight_tsv = Path(args.somatic_weight_tsv).resolve() if args.somatic_weight_tsv else None
    embedding_tsv_out = (
        Path(args.embedding_tsv_out).resolve()
        if args.embedding_tsv_out
        else (out_dir / f"{sample_id}_RNA_embedding.tsv").resolve()
    )

    must_exist = [exp_mat]
    if args.encoder4encode in {"fusion", "multiview_mut"}:
        must_exist.append(somatic_file)
    if args.encoder4encode == "fusion" and somatic_weight_tsv is not None:
        must_exist.append(somatic_weight_tsv)
    for _, module_path in module_embedding_specs:
        must_exist.append(module_path)
    if var_mat_gz is not None:
        must_exist.append(var_mat_gz)
    if spot_meta_tsv is not None:
        must_exist.append(spot_meta_tsv)
    if patho_img is not None:
        must_exist.append(patho_img)
    for p in must_exist:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")
    print(f"[INFO] output_dir={out_dir}")
    print(f"[INFO] sample_id={sample_id}")
    if module_embedding_specs:
        print(
            "[INFO] feature modules="
            + ",".join(["expression"] + [name for name, _ in module_embedding_specs])
        )
    spot_meta = load_spot_meta_strict(spot_meta_tsv) if spot_meta_tsv is not None else None
    expr = load_expression_matrix(
        exp_mat,
        expected_spots=(spot_meta.index.tolist() if spot_meta is not None else None),
    )
    expr.index = normalize_spot_ids(expr.index)
    has_spatial_coords = False

    if not uses_spatial_inputs:
        if spot_meta is not None:
            expr = expr.loc[expr.index.isin(spot_meta.index)]

            common = expr.index.intersection(spot_meta.index)
            if len(common) == 0:
                raise ValueError("No overlapping spots between expression and spot_meta.")
            expr = expr.loc[common]
            spot_meta = spot_meta.loc[common].copy()
            obs = pd.DataFrame(index=common)
            if "imageX" in spot_meta.columns and "imageY" in spot_meta.columns:
                has_spatial_coords = True
                tumor_prob = spot_meta["tumor"].astype(float)
                obs["imageX"] = spot_meta["imageX"].astype(float)
                obs["imageY"] = spot_meta["imageY"].astype(float)
                obs["tumor_prob"] = tumor_prob
                obs["cluster_label"] = (tumor_prob >= 0.5).astype(int)
                obs["is_tumor_cluster"] = (tumor_prob >= 0.5).astype(np.int8)
                obs["x_pixel"] = obs["imageX"].astype(float)
                obs["y_pixel"] = obs["imageY"].astype(float)
            elif "X" in spot_meta.columns and "Y" in spot_meta.columns:
                has_spatial_coords = True
                tumor_prob = spot_meta["tumor"].astype(float)
                obs["tumor_prob"] = tumor_prob
                obs["cluster_label"] = (tumor_prob >= 0.5).astype(int)
                obs["is_tumor_cluster"] = (tumor_prob >= 0.5).astype(np.int8)
                obs["x_pixel"] = spot_meta["X"].astype(float)
                obs["y_pixel"] = spot_meta["Y"].astype(float)
            else:
                obs["tumor_prob"] = np.zeros((len(common),), dtype=np.float32)
                obs["cluster_label"] = np.zeros((len(common),), dtype=int)
                obs["is_tumor_cluster"] = np.zeros((len(common),), dtype=np.int8)
                obs["x_pixel"] = np.arange(len(common), dtype=float)
                obs["y_pixel"] = np.zeros((len(common),), dtype=float)
        else:
            common = expr.index
            if len(common) == 0:
                raise ValueError("Expression matrix has no rows after loading.")
            obs = pd.DataFrame(index=common)
            obs["cluster_label"] = np.zeros((len(common),), dtype=int)
            obs["is_tumor_cluster"] = np.zeros((len(common),), dtype=np.int8)
            obs["x_pixel"] = np.arange(len(common), dtype=float)
            obs["y_pixel"] = np.zeros((len(common),), dtype=float)
    else:
        if spot_meta is None:
            raise ValueError("Spatial embedding requires spot_meta.")
        expr = expr.loc[expr.index.isin(spot_meta.index)]

        common = expr.index.intersection(spot_meta.index)
        if len(common) == 0:
            raise ValueError("No overlapping spots between expression and spot_meta.")
        expr = expr.loc[common]
        spot_meta = spot_meta.loc[common].copy()
        has_spatial_coords = True
        tumor_prob = spot_meta["tumor"].astype(float)

        missing_spatial = [c for c in ("imageX", "imageY") if c not in spot_meta.columns]
        if missing_spatial:
            raise ValueError(
                f"Spatial embedding requires columns {missing_spatial} in spot_meta: {spot_meta_tsv}"
            )
        obs = pd.DataFrame(index=common)
        obs["imageX"] = spot_meta["imageX"].astype(float)
        obs["imageY"] = spot_meta["imageY"].astype(float)
        obs["tumor_prob"] = tumor_prob
        obs["cluster_label"] = (tumor_prob >= 0.5).astype(int)
        obs["is_tumor_cluster"] = (tumor_prob >= 0.5).astype(np.int8)
        obs["x_pixel"] = obs["imageX"].astype(float)
        obs["y_pixel"] = obs["imageY"].astype(float)
    adata = AnnData(
        X=expr.to_numpy(dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=expr.columns.astype(str)),
    )
    adata.obs.index = common
    x_pixel = adata.obs["x_pixel"].round().astype(int).to_numpy()
    y_pixel = adata.obs["y_pixel"].round().astype(int).to_numpy()
    summary_json = out_dir / f"{sample_id}_embedding_inputs_summary.json"
    summary = {
        "sample_id": sample_id,
        "inputs": {
            "spot_meta_tsv": str(spot_meta_tsv) if spot_meta_tsv is not None else None,
            "patho_img": str(patho_img) if patho_img is not None else None,
            "exp_mat": str(exp_mat),
            "var_mat_gz": str(var_mat_gz) if var_mat_gz is not None else None,
            "somatic_file": str(somatic_file) if args.encoder4encode in {"fusion", "multiview_mut"} else None,
            "somatic_weight_tsv": str(somatic_weight_tsv) if args.encoder4encode == "fusion" and somatic_weight_tsv is not None else None,
            "module_embedding_tsv": [
                {"module": name, "path": str(path)}
                for name, path in module_embedding_specs
            ],
            "no_spatial": bool(not uses_spatial_inputs),
        },
        "counts": {
            "spots_expr_after_filter": int(expr.shape[0]),
            "genes_expr": int(expr.shape[1]),
            "spots_common": int(len(common)),
            "tumor_label_source_n": 1 if spot_meta_tsv is not None else 0,
        },
    }
    save_json(summary_json, summary)

    print(f"[INFO] embedding_spots={adata.n_obs}, genes={adata.n_vars}")

    image_rgb = None
    image_x_pixel = x_pixel
    image_y_pixel = y_pixel
    if patho_img is not None and has_spatial_coords:
        image_rgb = load_rgb_image(patho_img)
        if "imageY" in adata.obs.columns:
            image_y_pixel = (image_rgb.shape[0] - 1 - y_pixel).astype(int, copy=False)
        alignment_png = out_dir / f"{sample_id}_alignment_check.png"
        saved_alignment = plot_image_pixel_alignment(
            image=image_rgb,
            x_pixel=image_x_pixel,
            y_pixel=image_y_pixel,
            out_path=str(alignment_png),
            show_plot=False,
            compare_yflip=False,
            point_labels=adata.obs_names.tolist(),
        )
        if saved_alignment is not None:
            print(f"[INFO] Saved alignment check: {saved_alignment}")
    train_cfg_kwargs = {
        "lr": float(args.lr),
        "max_grad_norm": float(args.max_grad_norm),
        "max_epochs": int(args.max_epochs),
        "ed_normalization": args.ed_normalization,
        "lambda_pos": float(args.lambda_pos),
        "lambda_residual": float(args.lambda_residual),
        "log_every": int(args.log_every),
    }
    fit_kwargs = {
        "somatic_file": str(somatic_file) if args.encoder4encode in {"fusion", "multiview_mut"} else None,
        "spot_order": adata.obs_names.tolist(),
        "spot_name_transform": lambda s: str(s).strip().replace("x", "_"),
        "return_distance_matrix": True,
    }
    def _load_module_embedding_features(module_name: str, module_path: Path) -> np.ndarray:
        module_df = pd.read_csv(module_path, sep="\t", low_memory=False)
        if module_df.shape[1] < 2:
            raise ValueError(f"Module embedding TSV has no feature columns: {module_path}")
        key = normalize_spot_ids(module_df.iloc[:, 0])
        numeric = module_df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        numeric.index = key
        aligned = numeric.reindex(adata.obs_names.tolist())
        matched = aligned.notna().any(axis=1).to_numpy()
        if int(matched.sum()) < 2:
            raise ValueError(
                f"Module embedding '{module_name}' matched fewer than two spots in embedding order: {module_path}"
            )
        values = aligned.to_numpy(dtype=np.float32)
        col_fill = np.nanmean(values[matched], axis=0)
        col_fill[~np.isfinite(col_fill)] = 0.0
        missing = ~np.isfinite(values)
        if bool(missing.any()):
            values[missing] = np.take(col_fill, np.where(missing)[1])
        print(
            f"[INFO] feature module={module_name}: features={values.shape}, matched_spots={int(matched.sum())}"
        )
        return values.astype(np.float32, copy=False)
    fit_modalities: Dict[str, Any] = {
        "expr": expr.to_numpy(dtype=np.float32)
    }
    modality_specs: Dict[str, ModalitySpec] = {
        "expr": ModalitySpec(n_components=20, scale=True)
    }
    for module_name, module_path in module_embedding_specs:
        module_features = _load_module_embedding_features(module_name, module_path)
        fit_modalities[module_name] = module_features
        modality_specs[module_name] = ModalitySpec(
            n_components=max(1, int(module_features.shape[1])),
            scale=True,
        )
    if has_spatial_coords:
        fit_modalities["spatial"] = adata.obs[["x_pixel", "y_pixel"]].to_numpy(dtype=np.float32)
        modality_specs["spatial"] = ModalitySpec(n_components=2, scale=True)
    if image_rgb is not None:
        image_xy = np.column_stack([image_x_pixel, image_y_pixel]).astype(np.float32, copy=False)
        patho_features = sample_image_rgb_features(image_rgb, image_xy, radius=2)
        if patho_features.shape[1] > 0:
            fit_modalities["pathology"] = patho_features
            modality_specs["pathology"] = ModalitySpec(n_components=3, scale=True)
    fit_kwargs["modalities"] = fit_modalities
    print("[INFO] embedding feature modalities=" + ",".join(fit_modalities.keys()))

    embedder = PhyloEmbedder(
        model_cfg=ModelConfig(
            emb_dim=int(args.emb_dim),
            encoder=args.encoder4encode,
        ),
        train_cfg=TrainConfig(**train_cfg_kwargs),
        bootstrap_cfg=BootstrapConfig(drop_threshold=0.0),
        modality_specs=modality_specs,
        device=str(args.device),
        seed=int(args.seed),
    )
    fit_params = inspect.signature(embedder.fit).parameters
    if args.encoder4encode == "fusion" and somatic_weight_tsv is not None:
        if "somatic_weights" not in fit_params:
            raise RuntimeError("Installed spVarpy.PhyloEmbedder.fit does not support somatic_weights input.")
        somatic_weights, somatic_null_mean, somatic_null_sd = load_somatic_training_metadata_tsv(
            somatic_weight_tsv,
            somatic_file,
        )
        fit_kwargs["somatic_weights"] = somatic_weights
        if somatic_null_mean is not None and somatic_null_sd is not None:
            if "somatic_null_mean" in fit_params and "somatic_null_sd" in fit_params:
                fit_kwargs["somatic_null_mean"] = somatic_null_mean
                fit_kwargs["somatic_null_sd"] = somatic_null_sd
            else:
                print("[WARN] Installed spVarpy.PhyloEmbedder.fit does not support somatic null calibration input.")
    if has_spatial_coords:
        fit_kwargs["x_pixel"] = fit_modalities["spatial"][:, 0].tolist()
        fit_kwargs["y_pixel"] = fit_modalities["spatial"][:, 1].tolist()
    fit_kwargs = {k: v for k, v in fit_kwargs.items() if k in fit_params}
    fit_res = embedder.fit(**fit_kwargs)

    emb_cols = [f"emb_{i + 1}" for i in range(fit_res.embedding.shape[1])]
    emb_df = pd.DataFrame(fit_res.embedding, index=adata.obs_names, columns=emb_cols)
    emb_df.index.name = "pixel"
    emb_df.reset_index().to_csv(embedding_tsv_out, sep="\t", index=False)
    calibration_metadata = save_training_calibration(embedding_tsv_out, fit_res.train_result, adata.obs_names)
    summary.update(calibration_metadata)
    summary["mutation_profile_variant_ids"] = fit_res.train_result.mutation_variant_ids or []
    summary["encoder"] = args.encoder4encode
    summary["training_objective"] = "balanced_reconstruction" if args.encoder4encode in {"multiview", "multiview_mut"} else "energy_distance"
    save_json(summary_json, summary)
    learned_weight_tsv = out_dir / f"{sample_id}_learned_mutation_weights.tsv"
    if fit_res.train_result.variant_ids is not None and fit_res.train_result.variant_weights is not None:
        with open(learned_weight_tsv, "w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["variant_id", "learned_weight"])
            for variant_id, weight in zip(
                fit_res.train_result.variant_ids,
                np.asarray(fit_res.train_result.variant_weights, dtype=float).tolist(),
            ):
                writer.writerow([variant_id, f"{float(weight):.12g}"])
    loss_png = out_dir / f"{sample_id}_training_loss.png"

    save_loss_plot(
        losses=np.asarray(fit_res.train_result.losses, dtype=float),
        out_path=loss_png,
        sample_id=sample_id,
    )
    eval_out_dir = out_dir / str(args.eval_out_subdir)

    if (not has_spatial_coords) and not args.skip_eval:
        print("[INFO] Skip embedding evaluation requiring spatial coordinates/image.")
    elif not args.skip_eval:
        k_start = int(args.eval_k_min)
        k_end = int(args.eval_k_max)
        if k_start < 2 or k_end < k_start:
            raise ValueError("Invalid evaluation k range.")
        _ = evaluate_embedding(
            Z=fit_res.embedding,
            x=image_x_pixel,
            y=image_y_pixel,
            image=image_rgb,
            out_dir=str(eval_out_dir),
            method=str(args.eval_method),
            D=fit_res.distance_matrix,
            k_list=range(k_start, k_end + 1),
            seed=int(args.seed),
        )
    if bool(args.exclude_mitoembed):
        print("[INFO] Skip vafrank sidecar (--exclude_mitoembed).")
    else:
        if var_mat_gz is None:
            raise ValueError("Embedding requires --var-mat-gz for vafrank sidecar outputs.")
        run_vafrank_sidecar(
            args,
            out_dir=out_dir,
            sample_id=sample_id,
            var_mat_gz=var_mat_gz,
            spot_names=adata.obs_names.tolist(),
        )
    print(f"[INFO] Saved embedding TSV: {embedding_tsv_out}")


if __name__ == "__main__":
    main()
