from __future__ import annotations

from dataclasses import dataclass

from typing import Mapping, Optional

import torch
from torch import nn

from . import defaults


@dataclass
class ModelConfig:
    emb_dim: int = defaults.EMBEDDING_DIM
    residual_scale: float = defaults.MODEL_RESIDUAL_SCALE
    encoder: str = defaults.API_ENCODER
    branch_dim: int = defaults.MODEL_BRANCH_DIM


class MultimodalFusionEncoder(nn.Module):
    """Four-parameter modality fusion encoder with trainable feature projections."""

    def __init__(self, input_dims: Mapping[str, int], config: ModelConfig):
        super().__init__()
        self.config = config
        self.input_dims = {str(k): int(v) for k, v in input_dims.items() if int(v) > 0}
        if not self.input_dims:
            raise ValueError("MultimodalFusionEncoder requires at least one input modality.")

        self.modality_names = list(self.input_dims.keys())
        self.modality_logits = nn.Parameter(torch.zeros(len(self.modality_names), dtype=torch.float32))
        self.projections = nn.ModuleDict()
        for name in self.modality_names:
            layer = nn.Linear(self.input_dims[name], int(config.emb_dim))
            self._init_projection(layer)
            self.projections[name] = layer
        fusion_in = len(self.modality_names) * int(config.emb_dim)
        self.residual = nn.Sequential(
            nn.Linear(fusion_in, int(config.emb_dim)),
            nn.GELU(),
            nn.Linear(int(config.emb_dim), int(config.emb_dim)),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @staticmethod
    def _init_projection(layer: nn.Linear) -> None:
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.zero_()
            out_dim, in_dim = layer.weight.shape
            if in_dim <= out_dim:
                layer.weight[:in_dim, :in_dim].copy_(
                    torch.eye(in_dim, dtype=layer.weight.dtype, device=layer.weight.device)
                )
            else:
                nn.init.orthogonal_(layer.weight)

    def projected_modalities(self, X: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        offset = 0
        parts: list[tuple[str, torch.Tensor]] = []
        for name in self.modality_names:
            width = self.input_dims[name]
            x_m = X[:, offset : offset + width]
            offset += width
            parts.append((name, self.projections[name](x_m)))
        return parts

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [z_m for _, z_m in self.projected_modalities(X)]
        weights = torch.softmax(self.modality_logits, dim=0)
        weighted_parts = []
        z_base = torch.zeros_like(parts[0])
        for weight, z_m in zip(weights, parts):
            weighted = weight * z_m
            weighted_parts.append(weighted)
            z_base = z_base + weighted
        z = z_base + float(self.config.residual_scale) * self.residual(torch.cat(weighted_parts, dim=1))
        return z, z_base


class MultiViewAutoencoder(nn.Module):
    """Independent view branches, a linear bottleneck, and per-view reconstruction."""

    def __init__(self, input_dims: Mapping[str, int], config: ModelConfig):
        super().__init__()
        self.input_dims = dict(input_dims)
        self.modality_names = list(self.input_dims)
        self.branch_dim = int(config.branch_dim)
        self.view_encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(width, self.branch_dim), nn.ReLU())
            for width in self.input_dims.values()
        ])
        joint_dim = len(self.input_dims) * self.branch_dim
        self.to_latent = nn.Linear(joint_dim, int(config.emb_dim))
        self.from_latent = nn.Sequential(nn.Linear(int(config.emb_dim), joint_dim), nn.ReLU())
        self.view_decoders = nn.ModuleList([
            nn.Linear(self.branch_dim, width // 2 if config.encoder == "multiview_mut" and name == "mutation" else width)
            for name, width in self.input_dims.items()
        ])

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        inputs = X.split(list(self.input_dims.values()), dim=1)
        hidden = [encoder(x) for encoder, x in zip(self.view_encoders, inputs)]
        return self.to_latent(torch.cat(hidden, dim=1))

    def decode(self, z: torch.Tensor) -> list[torch.Tensor]:
        """Return continuous reconstructions, or ALT logits for the mutation view."""
        hidden = self.from_latent(z).split(self.branch_dim, dim=1)
        return [decoder(h) for decoder, h in zip(self.view_decoders, hidden)]

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        z = self.encode(X)
        return z, self.decode(z)


def weighted_mean(x: torch.Tensor, w: Optional[torch.Tensor] = None, eps: float = 1e-12) -> torch.Tensor:
    if w is None:
        return x.mean()
    w = w.reshape(-1).to(x.dtype)
    x = x.reshape(-1)
    return (x * w).sum() / (w.sum() + eps)


def read_event_energy_distance_from_distances(
    alt_counts: torch.Tensor,
    wt_counts: torch.Tensor,
    Z: torch.Tensor,
    dist: torch.Tensor,
    eps: float = 1e-12,
    normalization: str = "euclidean_diameter",
) -> torch.Tensor:
    """Use a shared differentiable distance matrix for a chunk of variants."""
    if alt_counts.ndim != 2 or wt_counts.ndim != 2:
        raise ValueError("alt_counts and wt_counts must be [B,N]")
    if alt_counts.shape != wt_counts.shape:
        raise ValueError("alt_counts and wt_counts must have the same shape")
    if Z.ndim != 2 or Z.shape[0] != alt_counts.shape[1]:
        raise ValueError("Z must be [N,D] and align with count matrices")
    if dist.shape != (Z.shape[0], Z.shape[0]):
        raise ValueError("dist must be [N,N] and align with Z")

    alt_total = alt_counts.sum(dim=1, keepdim=True)
    wt_total = wt_counts.sum(dim=1, keepdim=True)
    valid = (alt_total > eps) & (wt_total > eps)

    p = alt_counts / alt_total.clamp_min(eps)
    q = wt_counts / wt_total.clamp_min(eps)
    signed = p - q

    covered = (alt_counts + wt_counts) > 0
    if normalization == "euclidean_diameter":
        # Reduce one covered submatrix at a time without a [B,N,N] mask.
        scales = []
        for mask in covered:
            indices = torch.where(mask)[0]
            scales.append(
                dist[indices[:, None], indices[None, :]].reshape(-1).max(dim=0).values
                if indices.numel() > 1 else dist.new_zeros(())
            )
        scales = torch.stack(scales).clamp_min(eps)
    elif normalization == "max_axis_span":
        covered_3d = covered.unsqueeze(-1)
        upper = Z.unsqueeze(0).masked_fill(~covered_3d, float("-inf")).max(dim=1).values
        lower = Z.unsqueeze(0).masked_fill(~covered_3d, float("inf")).min(dim=1).values
        scales = (upper - lower).max(dim=1).values
        scales = torch.where(covered.any(dim=1), scales, torch.zeros_like(scales)).clamp_min(eps)
    else:
        raise ValueError(f"Unknown ED normalization: {normalization}")
    # No detach: changing the covered geometry changes both distance and scale.
    # cdist's matrix-multiply path can leave tiny nonzero diagonal entries.
    # Remove their quadratic contribution without allocating another [N,N] tensor.
    numerator = -((signed @ dist) * signed).sum(dim=1)
    numerator = numerator + (signed.square() * dist.diagonal()).sum(dim=1)
    ed = numerator / scales
    ed = torch.clamp(ed, min=0.0)
    return torch.where(valid.reshape(-1), ed, torch.zeros_like(ed))
