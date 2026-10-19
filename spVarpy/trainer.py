from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
from scipy.spatial.distance import pdist
import torch

from . import defaults
from .model import (
    ModelConfig,
    MultimodalFusionEncoder,
    MultiViewAutoencoder,
    read_event_energy_distance_from_distances,
)
from .spatial_null import (
    dense_distance,
    read_event_energy_calibration,
    variant_max_axis_span,
)
from .variants import VariantBootstrapper, VariantMatrix


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    lr: float = defaults.TRAIN_EMBEDDING_LR
    max_epochs: int = defaults.TRAIN_MAX_ITER
    weight_decay: float = defaults.TRAIN_WEIGHT_DECAY
    max_grad_norm: float = defaults.TRAIN_EMBEDDING_MAX_GRAD_NORM

    # Loss weights
    lambda_pos: float = defaults.TRAIN_LAMBDA_POS
    lambda_residual: float = defaults.TRAIN_LAMBDA_RESIDUAL
    use_null_calibration: bool = defaults.TRAIN_USE_NULL_CALIBRATION
    null_permutations: int = defaults.TRAIN_NULL_PERMUTATIONS
    null_min_sd: float = defaults.TRAIN_NULL_MIN_SD
    variant_chunk_size: int = defaults.TRAIN_VARIANT_CHUNK_SIZE
    ed_normalization: str = defaults.ED_NORMALIZATION

    # Logging
    log_every: int = defaults.TRAIN_LOG_EVERY


@dataclass
class TrainResult:
    embedding: np.ndarray
    similarity: Optional[np.ndarray]
    losses: np.ndarray
    pos_bootstrap_summary: Optional[dict]
    variant_ids: Optional[list[str]] = None
    variant_weights: Optional[np.ndarray] = None
    modality_names: Optional[list[str]] = None
    modality_weights: Optional[np.ndarray] = None
    null_mean: Optional[np.ndarray] = None
    null_sd: Optional[np.ndarray] = None
    null_calibration_mode: str = "raw_energy_no_spatial_reference"
    mutation_variant_ids: Optional[list[str]] = None


def resolve_torch_device(device: Optional[str] = None) -> str:
    requested = "auto" if device is None else str(device).strip().lower()
    if requested in {"", "auto", "gpu"}:
        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        return "cpu"
    return str(device)


def _estimate_null_calibration(
    *,
    somatic: VariantBootstrapper,
    reference_embedding: Optional[np.ndarray],
    precomputed_mean: Optional[np.ndarray],
    precomputed_sd: Optional[np.ndarray],
    train_cfg: TrainConfig,
    device: str,
    seed: int,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    # Legacy arrays have no count/spot/geometry/normalization provenance. Never
    # silently reuse a spatial-global or VAF-statistic null as this reference.
    if precomputed_mean is not None or precomputed_sd is not None:
        print("[phyloembed] Recompute supplied null statistics from the current fixed spatial reference.")
    if reference_embedding is None or not bool(train_cfg.use_null_calibration):
        return None, None
    if int(train_cfg.null_permutations) < 2:
        raise ValueError("Fixed spatial null calibration requires at least two permutations.")
    if not np.isfinite(train_cfg.null_min_sd) or float(train_cfg.null_min_sd) <= 0.0:
        raise ValueError("null_min_sd must be finite and positive.")
    ref = np.asarray(reference_embedding, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[0] != somatic.variants.n_spots or ref.shape[1] == 0:
        raise ValueError("Spatial reference must be [N,D] aligned to the training count columns.")
    alt = np.asarray(somatic.variants.Y, dtype=np.float64)
    depth = (alt + np.asarray(somatic.variants.wt_counts(), dtype=np.float64)
             if somatic.variants.depth is None else np.asarray(somatic.variants.depth, dtype=np.float64))
    mean = np.empty(somatic.variants.n_variants, dtype=np.float32)
    sd = np.empty_like(mean)
    rng = np.random.default_rng(int(seed) + 7919)
    for idx, variant_id in enumerate(somatic.variants.variant_ids):
        try:
            scale = variant_max_axis_span(ref, depth[idx])
            covered = depth[idx] > 0
            ad, dp = alt[idx, covered], depth[idx, covered]
            if (not np.isfinite(ad).all() or not np.isfinite(dp).all()
                    or np.any(ad < 0) or np.any(ad > dp)
                    or not np.allclose(ad, np.rint(ad), rtol=0, atol=1e-6)
                    or not np.allclose(dp, np.rint(dp), rtol=0, atol=1e-6)
                    or ad.sum() <= 0 or (dp - ad).sum() <= 0):
                raise ValueError("Fixed hypergeometric null requires integer ALT/DP with both ALT and WT evidence.")
            coords = ref[covered]
            if train_cfg.ed_normalization == "euclidean_diameter":
                scale = float(pdist(coords).max())
            normalized = (coords - coords.mean(axis=0)) / scale
            _, _, null_mu, null_sigma = read_event_energy_calibration(
                ad, dp, dense_distance(normalized),
                n_sim=int(train_cfg.null_permutations), rng=rng,
            )
            if not np.isfinite(null_mu) or not np.isfinite(null_sigma) or null_sigma < 0:
                raise ValueError("Permutation null did not produce finite mean and nonnegative standard deviation.")
            mean[idx] = null_mu
            sd[idx] = max(null_sigma, float(train_cfg.null_min_sd))
        except ValueError as exc:
            raise ValueError(f"Invalid fixed spatial reference null for variant {variant_id!r}: {exc}") from exc
    return (
        torch.tensor(mean, dtype=torch.float32, device=device),
        torch.tensor(sd, dtype=torch.float32, device=device),
    )


def full_variant_score(
    z: torch.Tensor,
    alt: torch.Tensor,
    wt: torch.Tensor,
    weights: torch.Tensor,
    null_mean: Optional[torch.Tensor],
    null_sd: Optional[torch.Tensor],
    *,
    chunk_size: int,
    ed_normalization: str = defaults.ED_NORMALIZATION,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One full weighted objective; chunks change memory use, never membership/weights."""
    if int(chunk_size) <= 0:
        raise ValueError("variant_chunk_size must be positive.")
    dist = torch.cdist(z, z, p=2)
    objective = z.sum() * 0.0
    ed_sum = z.new_zeros(())
    score_sum = z.new_zeros(())
    for start in range(0, alt.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), alt.shape[0])
        ed = read_event_energy_distance_from_distances(
            alt[start:end], wt[start:end], z, dist, normalization=ed_normalization,
        )
        score = ((ed - null_mean[start:end]) / null_sd[start:end]
                 if null_mean is not None and null_sd is not None else ed)
        objective = objective + (weights[start:end] * score).sum()
        ed_sum = ed_sum + ed.detach().sum()
        score_sum = score_sum + score.detach().sum()
    return objective, ed_sum / alt.shape[0], score_sum / alt.shape[0]


def _initialize_z_base_weights(
    *,
    model: MultimodalFusionEncoder,
    X_t: torch.Tensor,
    somatic: Optional[VariantBootstrapper],
    null_mean: Optional[torch.Tensor],
    null_sd: Optional[torch.Tensor],
    train_cfg: TrainConfig,
    device: str,
    alt: Optional[torch.Tensor] = None,
    wt: Optional[torch.Tensor] = None,
    variant_weights: Optional[torch.Tensor] = None,
) -> None:
    n_mod = len(model.modality_names)
    if somatic is None or n_mod == 0:
        return
    if alt is None or wt is None or variant_weights is None:
        raise ValueError("Modality initialization requires all fixed training variants and weights.")
    with torch.no_grad():
        parts = [z_m.detach() for _, z_m in model.projected_modalities(X_t)]
    optim = torch.optim.Adam([model.modality_logits], lr=0.05)
    for _ in range(100):
        optim.zero_grad(set_to_none=True)
        weights = torch.softmax(model.modality_logits, dim=0)
        z_base = torch.zeros_like(parts[0])
        for idx, part in enumerate(parts):
            z_base = z_base + weights[idx] * part
        score, _, _ = full_variant_score(
            z_base, alt, wt, variant_weights, null_mean, null_sd,
            chunk_size=train_cfg.variant_chunk_size, ed_normalization=train_cfg.ed_normalization,
        )
        if not bool(torch.isfinite(score)):
            raise RuntimeError("Non-finite fixed-variant objective during modality initialization.")
        (-score).backward()
        optim.step()


def train_phylo_embedding(
    *,
    X: np.ndarray,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    somatic: Optional[VariantBootstrapper] = None,
    device: Optional[str] = None,
    seed: int = 0,
    feature_dims: Optional[Mapping[str, int]] = None,
    null_calibration_embedding: Optional[np.ndarray] = None,
    somatic_null_mean: Optional[Sequence[float]] = None,
    somatic_null_sd: Optional[Sequence[float]] = None,
    mutation_profile: Optional[VariantMatrix] = None,
) -> TrainResult:
    """Train a nonlinear multimodal encoder to produce a phylogenetic embedding.

    The objective uses somatic read-event energy distance in the embedding:
      - ALT and WT read distributions are compared per somatic variant.
      - m/n is interpreted as ALT/depth, so WT = depth - ALT.

    Parameters
    ----------
    X:
        Node features (n_spots x n_features).
    somatic:
        VariantBootstrapper object (can be None).
    """

    device = resolve_torch_device(device)
    print(f"[phyloembed] device={device}")

    torch.manual_seed(int(seed))

    X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32, device=device)
    input_dims = dict(feature_dims) if feature_dims is not None else {"features": int(X_t.shape[1])}
    if model_cfg.encoder in {"multiview", "multiview_mut"}:
        if int(train_cfg.max_epochs) <= 0:
            raise ValueError("Autoencoder training requires max_epochs > 0.")
        mutation_ids = None
        if model_cfg.encoder == "multiview_mut":
            if mutation_profile is None or mutation_profile.depth is None:
                raise ValueError("multiview_mut requires an ALT/depth mutation profile.")
            if mutation_profile.n_spots != X_t.shape[0] or "mutation" in input_dims:
                raise ValueError("Mutation counts must align to feature spots; 'mutation' is a reserved view name.")
            mut_alt = torch.tensor(mutation_profile.Y.T, dtype=torch.float32, device=device)
            mut_depth = torch.tensor(mutation_profile.depth.T, dtype=torch.float32, device=device)
            if (not bool(torch.isfinite(mut_alt).all() & torch.isfinite(mut_depth).all())
                    or bool((mut_alt < 0).any() | (mut_depth < mut_alt).any())):
                raise ValueError("Mutation counts require finite values with 0 <= ALT <= depth.")
            variant_depth = mut_depth.sum(dim=0)
            covered_variants = variant_depth > 0
            if not bool(covered_variants.any()):
                raise ValueError("Mutation profile has no covered variants after spot alignment.")
            vaf = (mut_alt + 1.0) / (mut_depth + 2.0)
            mutation_inputs = torch.cat([vaf, (mut_depth > 0).to(vaf.dtype)], dim=1)
            X_t = torch.cat([X_t, mutation_inputs], dim=1)
            input_dims["mutation"] = mutation_inputs.shape[1]
            mutation_ids = list(mutation_profile.variant_ids)
            mut_wt = mut_depth - mut_alt
            # Subtract the saturated-model NLL so perfect reconstruction has zero loss.
            saturated = (torch.xlogy(mut_alt, mut_alt / mut_depth.clamp_min(1))
                         + torch.xlogy(mut_wt, mut_wt / mut_depth.clamp_min(1)))
        model = MultiViewAutoencoder(input_dims=input_dims, config=model_cfg).to(device)
        inputs = X_t.split(list(input_dims.values()), dim=1)
        optim = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        losses = []
        print(f"[phyloembed] encoder={model_cfg.encoder}; objective=balanced_reconstruction")
        model.train()
        for epoch in range(int(train_cfg.max_epochs)):
            optim.zero_grad(set_to_none=True)
            _, reconstructed = model(X_t)
            continuous_predictions = reconstructed[:-1] if mutation_ids is not None else reconstructed
            view_losses = [
                (original - prediction).square().mean()
                for original, prediction in zip(inputs, continuous_predictions)
            ]
            if mutation_ids is not None:
                logits = reconstructed[-1]
                # Depth is observed, not reconstructed. DP=0 contributes no loss.
                nll = mut_depth * torch.nn.functional.softplus(logits) - mut_alt * logits
                deviance = 2 * (nll + saturated).sum(dim=0) / variant_depth.clamp_min(1)
                view_losses.append(deviance[covered_variants].mean())
            loss = torch.stack(view_losses).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite autoencoder reconstruction loss at epoch {epoch}.")
            loss.backward()
            if float(train_cfg.max_grad_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.max_grad_norm))
            optim.step()
            losses.append(float(loss.detach().cpu().item()))
            if train_cfg.log_every and epoch % int(train_cfg.log_every) == 0:
                print(f"[phyloembed] epoch={epoch}  reconstruction_loss={losses[-1]:.4f}")
        model.eval()
        with torch.no_grad():
            embedding = model.encode(X_t).cpu().numpy().astype(np.float32)
        return TrainResult(
            embedding=embedding,
            similarity=None,
            losses=np.asarray(losses, dtype=np.float32),
            pos_bootstrap_summary=None,
            modality_names=model.modality_names,
            null_calibration_mode="not_applicable_autoencoder",
            mutation_variant_ids=mutation_ids,
        )
    if model_cfg.encoder != "fusion":
        raise ValueError(f"Unknown encoder: {model_cfg.encoder}")
    if int(train_cfg.variant_chunk_size) <= 0:
        raise ValueError("variant_chunk_size must be positive.")
    alt = wt = fixed_weights = None
    fixed_weights_np = None
    if somatic is not None:
        alt_np = np.asarray(somatic.variants.Y, dtype=np.float32)
        wt_np = np.asarray(somatic.variants.wt_counts(), dtype=np.float32)
        if (alt_np.shape[0] == 0 or not np.isfinite(alt_np).all() or not np.isfinite(wt_np).all()
                or np.any(alt_np < 0) or np.any(wt_np < 0)):
            raise ValueError("Training requires nonempty, finite, nonnegative variant read counts.")
        if somatic.variants.depth is not None and np.any(alt_np > somatic.variants.depth):
            raise ValueError("Training ALT counts exceed depth.")
        valid = (alt_np.sum(axis=1) > 0) & (wt_np.sum(axis=1) > 0)
        if not valid.all():
            invalid_ids = [somatic.variants.variant_ids[i] for i in np.flatnonzero(~valid)[:5]]
            raise ValueError(f"Training variants lack ALT or WT evidence after spot alignment: {invalid_ids}")
        fixed_weights_np = np.asarray(somatic.weights, dtype=np.float64).reshape(-1)
        if (fixed_weights_np.shape != (alt_np.shape[0],) or not np.isfinite(fixed_weights_np).all()
                or np.any(fixed_weights_np < 0) or fixed_weights_np.sum() <= 0):
            raise ValueError("Training weights must align to all variants, be finite/nonnegative, and have positive sum.")
        fixed_weights_np = (fixed_weights_np / fixed_weights_np.sum()).astype(np.float32)
        alt = torch.tensor(alt_np, device=device)
        wt = torch.tensor(wt_np, device=device)
        fixed_weights = torch.tensor(fixed_weights_np, device=device)
    null_mean, null_sd = (
        _estimate_null_calibration(
            somatic=somatic,
            reference_embedding=null_calibration_embedding,
            precomputed_mean=None if somatic_null_mean is None else np.asarray(somatic_null_mean, dtype=np.float32),
            precomputed_sd=None if somatic_null_sd is None else np.asarray(somatic_null_sd, dtype=np.float32),
            train_cfg=train_cfg,
            device=device,
            seed=seed,
        )
        if somatic is not None
        else (None, None)
    )
    null_calibration_mode = (
        "raw_energy_null_calibration_disabled" if not bool(train_cfg.use_null_calibration)
        else "fixed_spatial_reference" if null_mean is not None
        else "raw_energy_no_spatial_reference"
    )
    print(f"[phyloembed] null_calibration_mode={null_calibration_mode}; full fixed-variant objective; ed_normalization={train_cfg.ed_normalization}")

    model = MultimodalFusionEncoder(input_dims=input_dims, config=model_cfg).to(device)
    _initialize_z_base_weights(
        model=model,
        X_t=X_t,
        somatic=somatic,
        null_mean=null_mean,
        null_sd=null_sd,
        train_cfg=train_cfg,
        device=device,
        alt=alt,
        wt=wt,
        variant_weights=fixed_weights,
    )
    model.train()

    optim_params = list(model.parameters())
    optim = torch.optim.Adam(optim_params, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    losses = []

    for epoch in range(int(train_cfg.max_epochs)):
        optim.zero_grad(set_to_none=True)

        z, z_base = model(X_t)

        loss = torch.zeros((), dtype=torch.float32, device=device)

        if somatic is not None:
            L_pos, ed, score = full_variant_score(
                z, alt, wt, fixed_weights, null_mean, null_sd,
                chunk_size=train_cfg.variant_chunk_size, ed_normalization=train_cfg.ed_normalization,
            )
            loss = loss - float(train_cfg.lambda_pos) * L_pos
        else:
            L_pos = None
            ed = None
            score = None
        if train_cfg.lambda_residual != 0:
            loss = loss + float(train_cfg.lambda_residual) * (z - z_base).pow(2).mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite fixed-variant training loss at epoch {epoch}.")
        loss.backward()
        if float(train_cfg.max_grad_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(optim_params, float(train_cfg.max_grad_norm))
        optim.step()

        losses.append(float(loss.detach().cpu().item()))

        if train_cfg.log_every and (epoch % int(train_cfg.log_every) == 0):
            parts = [f"epoch={epoch}", f"loss={losses[-1]:.4f}"]
            if L_pos is not None:
                parts.append(f"L_pos={float(L_pos.detach().cpu()):.4f}")
            if ed is not None:
                parts.append(f"ED={float(ed.detach().mean().cpu()):.4f}")
            if score is not None:
                parts.append(f"Score={float(score.detach().mean().cpu()):.4f}")
            if somatic is not None:
                parts.append(f"som_fixed={somatic.variants.n_variants}")
            print("[phyloembed] " + "  ".join(parts))
    model.eval()
    with torch.no_grad():
        z, _ = model(X_t)
    z_np = z.detach().cpu().numpy().astype(np.float32)
    modality_weights = torch.softmax(model.modality_logits, dim=0).detach().cpu().numpy().astype(np.float32)

    return TrainResult(
        embedding=z_np,
        similarity=None,
        losses=np.asarray(losses, dtype=np.float32),
        pos_bootstrap_summary=somatic.summary() if somatic is not None else None,
        variant_ids=None if somatic is None else list(somatic.variants.variant_ids),
        variant_weights=fixed_weights_np,
        modality_names=list(model.modality_names),
        modality_weights=modality_weights,
        null_mean=None if null_mean is None else null_mean.detach().cpu().numpy().copy(),
        null_sd=None if null_sd is None else null_sd.detach().cpu().numpy().copy(),
        null_calibration_mode=null_calibration_mode,
    )
