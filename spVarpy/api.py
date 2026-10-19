from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .modalities import ModalitySpec, assemble_features, to_numpy
from .model import ModelConfig
from .trainer import TrainConfig, TrainResult, train_phylo_embedding
from .variants import BootstrapConfig, VariantBootstrapper, VariantMatrix, load_mn_tsv_as_counts


@dataclass
class FitResult:
    embedding: np.ndarray
    distance_matrix: Optional[np.ndarray]
    train_result: TrainResult
    feature_dims: Dict[str, int]


class PhyloEmbedder:
    def __init__(
        self,
        *,
        model_cfg: Optional[ModelConfig] = None,
        train_cfg: Optional[TrainConfig] = None,
        bootstrap_cfg: Optional[BootstrapConfig] = None,
        modality_specs: Optional[Mapping[str, ModalitySpec]] = None,
        device: Optional[str] = None,
        seed: int = 0,
    ):
        self.model_cfg = model_cfg or ModelConfig()
        self.train_cfg = train_cfg or TrainConfig()
        self.bootstrap_cfg = bootstrap_cfg or BootstrapConfig()
        self.modality_specs = dict(modality_specs) if modality_specs is not None else None
        self.device = device
        self.seed = int(seed)

        self.embedding_: Optional[np.ndarray] = None
        self.distance_matrix_: Optional[np.ndarray] = None
        self.train_result_: Optional[TrainResult] = None
        self.feature_dims_: Optional[Dict[str, int]] = None

    def fit(
        self,
        *,
        modalities: Mapping[str, Any],
        x_pixel: Optional[Sequence[float]] = None,
        y_pixel: Optional[Sequence[float]] = None,
        # Variant guidance (optional but recommended)
        somatic_file: Optional[str] = None,
        somatic_matrix: Optional[np.ndarray] = None,
        somatic_ids: Optional[Sequence[str]] = None,
        somatic_weights: Optional[Sequence[float]] = None,
        somatic_null_mean: Optional[Sequence[float]] = None,
        somatic_null_sd: Optional[Sequence[float]] = None,
        # spot alignment for file input
        spot_order: Optional[Sequence[str]] = None,
        spot_name_transform: Optional[Any] = None,
        return_distance_matrix: bool = True,
    ) -> FitResult:
        """Fit the model and return embedding (+ optional distance matrix).

        Notes
        -----
        - You can provide variants either as files (m/n TSV) or as already-aligned binary matrices.
        - When using files, provide `spot_order` (typically adata.obs_names) so spots align.
          If your spot IDs differ between modalities and files, use `spot_name_transform`.
        - In `modalities`, you can pass count-style SNP/somatic inputs as dicts, e.g.:
          `{\"alt_counts\": ..., \"total_counts\": ...}` or `{\"mn_tsv_file\": ...}`.
        - Spatial coordinates define a fixed, variant-normalized permutation null.
          Its actual mean/effective SD are returned in ``train_result``. Supplied
          legacy null arrays without geometry/count provenance are not reused.
        """

        feat_res = assemble_features(
            modalities,
            specs=self.modality_specs,
            default_n_components=20,
            default_scale=True,
            random_state=self.seed,
            spot_order=spot_order,
            spot_name_transform=spot_name_transform,
        )
        X = feat_res.X
        self.feature_dims_ = feat_res.per_modality_dims
        null_calibration_embedding: Optional[np.ndarray] = None
        if self.model_cfg.encoder == "fusion":
            if x_pixel is not None and y_pixel is not None:
                null_calibration_embedding = np.column_stack(
                    [np.asarray(x_pixel, dtype=np.float32), np.asarray(y_pixel, dtype=np.float32)]
                )
            elif x_pixel is not None or y_pixel is not None:
                raise ValueError("Provide both x_pixel and y_pixel, or neither.")
            elif "spatial" in modalities and modalities["spatial"] is not None:
                spatial_features = to_numpy(modalities["spatial"]).astype(np.float32, copy=False)
                if spatial_features.ndim != 2 or spatial_features.shape[0] != X.shape[0]:
                    raise ValueError("Spatial reference features must align to the embedding spot order.")
                null_calibration_embedding = spatial_features

        som_boot: Optional[VariantBootstrapper] = None
        mutation_profile: Optional[VariantMatrix] = None

        if self.model_cfg.encoder == "fusion" and somatic_matrix is not None:
            if somatic_ids is None:
                somatic_ids = [f"som_{i}" for i in range(somatic_matrix.shape[0])]
            som_var = VariantMatrix(Y=np.asarray(somatic_matrix, dtype=np.float32), variant_ids=list(somatic_ids))
            som_boot = VariantBootstrapper(
                som_var,
                config=self.bootstrap_cfg,
                initial_weights=somatic_weights,
            )
        elif self.model_cfg.encoder == "fusion" and somatic_file is not None:
            alt, depth, ids, _ = load_mn_tsv_as_counts(
                somatic_file,
                spot_order=spot_order,
                spot_name_transform=spot_name_transform,
            )
            som_var = VariantMatrix(Y=alt, depth=depth, variant_ids=ids)
            som_boot = VariantBootstrapper(
                som_var,
                config=self.bootstrap_cfg,
                initial_weights=somatic_weights,
            )

        if self.model_cfg.encoder == "multiview_mut":
            if somatic_file is None:
                raise ValueError("multiview_mut requires somatic_file with the selected ALT/depth variants.")
            alt, depth, ids, _ = load_mn_tsv_as_counts(
                somatic_file, spot_order=spot_order, spot_name_transform=spot_name_transform,
            )
            mutation_profile = VariantMatrix(Y=alt, depth=depth, variant_ids=ids)

        n_spots = X.shape[0]
        if som_boot is not None and som_boot.variants.n_spots != n_spots:
            raise ValueError(
                f"somatic variants n_spots={som_boot.variants.n_spots} does not match features n_spots={n_spots}. "
                "Check spot_order / alignment."
            )

        tr = train_phylo_embedding(
            X=X,
            model_cfg=self.model_cfg,
            train_cfg=self.train_cfg,
            somatic=som_boot,
            device=self.device,
            seed=self.seed,
            feature_dims=feat_res.per_modality_dims,
            null_calibration_embedding=null_calibration_embedding,
            somatic_null_mean=somatic_null_mean,
            somatic_null_sd=somatic_null_sd,
            mutation_profile=mutation_profile,
        )
        if mutation_profile is not None:
            feat_res.per_modality_dims["mutation"] = 2 * mutation_profile.n_variants

        self.embedding_ = tr.embedding
        self.train_result_ = tr

        if return_distance_matrix:
            self.distance_matrix_ = self._pairwise_dist(self.embedding_)
        else:
            self.distance_matrix_ = None

        return FitResult(
            embedding=self.embedding_,
            distance_matrix=self.distance_matrix_,
            train_result=tr,
            feature_dims=self.feature_dims_,
        )

    @staticmethod
    def _pairwise_dist(Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float32)
        from scipy.spatial.distance import cdist

        return cdist(Z, Z, metric="euclidean").astype(np.float32)
