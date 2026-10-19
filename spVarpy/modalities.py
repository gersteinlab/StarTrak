from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


def to_numpy(X: Any) -> np.ndarray:
    """Convert common matrix types to a dense numpy array.

    Supported:
      - numpy arrays
      - scipy sparse matrices
      - pandas DataFrame
      - torch tensors
      - AnnData (uses .X)
    """
    if X is None:
        raise ValueError("X is None")
    # AnnData
    if hasattr(X, "X") and hasattr(X, "shape"):
        try:
            return to_numpy(X.X)
        except Exception:
            pass
    # pandas DataFrame
    if hasattr(X, "to_numpy") and callable(getattr(X, "to_numpy")):
        try:
            return np.asarray(X.to_numpy())
        except Exception:
            pass
    # torch tensor
    if hasattr(X, "detach") and callable(getattr(X, "detach")):
        try:
            return np.asarray(X.detach().cpu().numpy())
        except Exception:
            pass
    # scipy sparse
    if issparse(X):
        return X.toarray()
    return np.asarray(X)


@dataclass
class ModalitySpec:
    """How to featurize a single matrix modality.

    Notes
    -----
    - Standard matrix modalities use `n_components` + optional `scale` + PCA.
    - Count-based SNP/somatic modalities use `n_components` as the SVD target dim.
    - For count-based modalities, you can optionally drop the first SVD component,
      which is often coverage-driven.
    """

    n_components: int = 50
    scale: bool = True

    # Count-modality options (used only for alt/total or m/n inputs)
    residual_method: str = "deviance"  # "deviance" or "pearson"
    drop_first_component: bool = False
    pseudocount_alt: float = 0.5
    pseudocount_total: float = 1.0
    eps: float = 1e-8
    clip: float = 6.0
    block_size: int = 256


@dataclass
class FeatureAssemblyResult:
    X: np.ndarray
    per_modality_dims: Dict[str, int]


def _fit_transform_one(
    X: np.ndarray,
    spec: ModalitySpec,
    *,
    random_state: int = 0,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("Each modality must be a 2D matrix of shape (n_spots, n_features)")
    if spec.scale:
        scaler = StandardScaler(with_mean=True, with_std=True)
        X = scaler.fit_transform(X).astype(np.float32)
    n_samples, n_feat = X.shape
    n_comp = int(spec.n_components) if spec.n_components is not None else n_feat
    if n_comp <= 0:
        raise ValueError("n_components must be positive")
    n_comp = min(n_comp, n_feat, n_samples)

    if n_comp < n_feat:
        pca = PCA(n_components=n_comp, random_state=random_state)
        X = pca.fit_transform(X).astype(np.float32)
    return X


def genotype_counts_to_snp_embedding(
    alt_counts: Any,
    total_counts: Any,
    *,
    n_components: int = 50,
    drop_first_component: bool = False,
    method: str = "deviance",
    pseudocount_alt: float = 0.5,
    pseudocount_total: float = 1.0,
    eps: float = 1e-8,
    clip: Optional[float] = 6.0,
    block_size: int = 256,
    seed: int = 0,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert per-spot per-variant allele counts (m/n) into a low-dim SNP embedding.

    Parameters
    ----------
    alt_counts, total_counts:
        2D arrays with shape (n_spots, n_variants).

    Returns
    -------
    Z : np.ndarray
        Low-dimensional SNP embedding with shape (n_spots, k).
    p0 : np.ndarray
        Baseline allele fraction per variant.
    """
    alt = np.asarray(to_numpy(alt_counts), dtype=np.float32)
    tot = np.asarray(to_numpy(total_counts), dtype=np.float32)

    if alt.shape != tot.shape:
        raise ValueError(f"alt_counts.shape {alt.shape} != total_counts.shape {tot.shape}")
    if alt.ndim != 2:
        raise ValueError("alt_counts/total_counts must be 2D (n_spots, n_variants)")
    col_alt = alt.sum(axis=0)
    col_tot = tot.sum(axis=0)
    p0 = (col_alt + float(pseudocount_alt)) / (col_tot + float(pseudocount_total))
    p0 = np.clip(p0, float(eps), 1.0 - float(eps)).astype(np.float32)

    n_spots, n_vars = alt.shape
    R = np.zeros((n_spots, n_vars), dtype=np.float32)

    for start in range(0, n_vars, int(block_size)):
        end = min(n_vars, start + int(block_size))
        a = alt[:, start:end]
        n = tot[:, start:end]
        p = p0[start:end][None, :]

        mu = n * p

        if method == "pearson":
            var = mu * (1.0 - p) + float(eps)
            r = (a - mu) / np.sqrt(var)
        elif method == "deviance":
            b = n - a
            mu2 = n - mu
            term1 = np.where(a > 0.0, a * np.log((a + float(eps)) / (mu + float(eps))), 0.0)
            term2 = np.where(b > 0.0, b * np.log((b + float(eps)) / (mu2 + float(eps))), 0.0)
            dev = 2.0 * (term1 + term2)
            r = np.sign(a - mu) * np.sqrt(np.maximum(dev, 0.0))
        else:
            raise ValueError("method must be 'deviance' or 'pearson'")
        # no depth -> no signal
        r = np.where(n > 0.0, r, 0.0)

        if clip is not None:
            r = np.clip(r, -float(clip), float(clip))
        R[:, start:end] = r.astype(np.float32, copy=False)
    extra = 1 if bool(drop_first_component) else 0
    k = int(n_components) + extra
    k = min(k, R.shape[0], R.shape[1])
    k = max(k, 2 if drop_first_component else 1)

    svd = TruncatedSVD(n_components=k, random_state=int(seed))
    Z = svd.fit_transform(R).astype(np.float32)

    if drop_first_component and Z.shape[1] >= 2:
        Z = Z[:, 1:]
    if scale:
        Z = StandardScaler(with_mean=True, with_std=True).fit_transform(Z).astype(np.float32)
    return Z, p0


def _parse_mn_entry(entry: Any) -> Tuple[float, float]:
    s = str(entry).strip()
    if s == "" or s.lower() == "nan":
        return 0.0, 0.0
    left, sep, right = s.partition("/")
    if sep == "":
        raise ValueError(f"Expected m/n entry, got: {entry!r}")
    return float(left), float(right)


def _parse_mn_matrix_strings(mn_matrix: Any) -> Tuple[np.ndarray, np.ndarray]:
    arr = to_numpy(mn_matrix)
    if arr.ndim != 2:
        raise ValueError(f"mn_matrix must be 2D, got {arr.shape}")
    arr_obj = np.asarray(arr, dtype=object)
    alt = np.zeros(arr_obj.shape, dtype=np.float32)
    tot = np.zeros(arr_obj.shape, dtype=np.float32)

    rows, cols = arr_obj.shape
    for r in range(rows):
        for c in range(cols):
            val = arr_obj[r, c]
            if val is None:
                continue
            sval = str(val).strip()
            if sval == "" or sval.lower() == "nan":
                continue
            try:
                m, n = _parse_mn_entry(sval)
            except Exception as exc:
                raise ValueError(f"Invalid m/n entry at row={r}, col={c}: {val!r}") from exc
            alt[r, c] = m
            tot[r, c] = n
    return alt, tot


def _load_mn_tsv_counts(
    filepath: str,
    *,
    spot_order: Optional[Sequence[str]] = None,
    spot_name_transform: Optional[Callable[[str], str]] = None,
) -> Tuple[np.ndarray, np.ndarray, Sequence[str], Sequence[str]]:
    """Load variant-by-spot m/n TSV and return spot-by-variant alt/total counts.

    Expected format
    ---------------
    - TSV
    - first column: variant id
    - remaining columns: spot ids
    - entries: m/n
    """
    df = pd.read_csv(filepath, sep="\t", dtype=str).fillna("")
    if df.shape[1] < 2:
        raise ValueError(f"m/n TSV must have >=2 columns, got shape {df.shape}: {filepath}")
    variant_ids = df.iloc[:, 0].astype(str).tolist()
    data = df.iloc[:, 1:]
    spot_names = list(data.columns)

    if spot_order is not None:
        order = list(spot_order)
        if spot_name_transform is not None:
            order = [spot_name_transform(s) for s in order]
        available = set(spot_names)
        valid = [s for s in order if s in available]
        missing = [s for s in order if s not in available]
        if missing:
            print(f"[phyloembed] Warning: {len(missing)} spots in spot_order not found in {filepath}.")
        if not valid:
            raise ValueError("No spots from spot_order were found in the m/n modality file.")
        data = data[valid]
        spot_names = valid
    arr = data.to_numpy(dtype=object)
    alt_v_s = np.zeros(arr.shape, dtype=np.float32)
    tot_v_s = np.zeros(arr.shape, dtype=np.float32)

    mask = arr != ""
    rows, cols = np.where(mask)
    for r, c in zip(rows.tolist(), cols.tolist()):
        try:
            m, n = _parse_mn_entry(arr[r, c])
        except Exception:
            continue
        alt_v_s[r, c] = m
        tot_v_s[r, c] = n
    # convert from variant-by-spot -> spot-by-variant
    alt_s_v = alt_v_s.T
    tot_s_v = tot_v_s.T
    return alt_s_v, tot_s_v, spot_names, variant_ids


def _transform_count_modality(
    data: Mapping[str, Any],
    spec: ModalitySpec,
    *,
    random_state: int,
    spot_order: Optional[Sequence[str]],
    spot_name_transform: Optional[Callable[[str], str]],
) -> np.ndarray:
    """Transform count-style SNP/somatic modality into a dense low-dimensional feature matrix.

    Supported dict formats
    ----------------------
    1) {"alt_counts": <N,V>, "total_counts": <N,V>}
    2) {"mn_matrix": <2D m/n strings>, "axis": "spots_by_variants" | "variants_by_spots"}
    3) {"mn_tsv_file": "/path/to/file.tsv[.gz]"}
    """
    if "alt_counts" in data and "total_counts" in data:
        alt = to_numpy(data["alt_counts"])
        tot = to_numpy(data["total_counts"])
        axis = str(data.get("axis", "spots_by_variants")).lower()
        if axis in {"variants_by_spots", "v_by_s", "variant_by_spot"}:
            alt = np.asarray(alt).T
            tot = np.asarray(tot).T
        elif axis not in {"spots_by_variants", "s_by_v", "spot_by_variant"}:
            raise ValueError("alt/total axis must be 'spots_by_variants' or 'variants_by_spots'")
    elif "mn_matrix" in data:
        alt, tot = _parse_mn_matrix_strings(data["mn_matrix"])
        axis = str(data.get("axis", "spots_by_variants")).lower()
        if axis in {"variants_by_spots", "v_by_s", "variant_by_spot"}:
            alt = alt.T
            tot = tot.T
        elif axis not in {"spots_by_variants", "s_by_v", "spot_by_variant"}:
            raise ValueError("mn_matrix axis must be 'spots_by_variants' or 'variants_by_spots'")
    elif "mn_tsv_file" in data or "mn_file" in data:
        fp = str(data.get("mn_tsv_file", data.get("mn_file")))
        alt, tot, _, _ = _load_mn_tsv_counts(
            fp,
            spot_order=spot_order,
            spot_name_transform=spot_name_transform,
        )
    else:
        raise ValueError(
            "Count modality dict must contain either alt_counts+total_counts, mn_matrix, or mn_tsv_file."
        )
    method = str(data.get("method", spec.residual_method)).lower()
    drop_first = bool(data.get("drop_first_component", spec.drop_first_component))
    scale = bool(data.get("scale", spec.scale))
    clip = data.get("clip", spec.clip)

    Z, _ = genotype_counts_to_snp_embedding(
        alt_counts=alt,
        total_counts=tot,
        n_components=int(spec.n_components),
        drop_first_component=drop_first,
        method=method,
        pseudocount_alt=float(data.get("pseudocount_alt", spec.pseudocount_alt)),
        pseudocount_total=float(data.get("pseudocount_total", spec.pseudocount_total)),
        eps=float(data.get("eps", spec.eps)),
        clip=None if clip is None else float(clip),
        block_size=int(data.get("block_size", spec.block_size)),
        seed=int(data.get("seed", random_state)),
        scale=scale,
    )
    return Z.astype(np.float32)


def _fit_transform_modality(
    name: str,
    data: Any,
    spec: ModalitySpec,
    *,
    random_state: int,
    spot_order: Optional[Sequence[str]],
    spot_name_transform: Optional[Callable[[str], str]],
) -> np.ndarray:
    """Route a modality through either standard matrix path or count-modality path."""
    if isinstance(data, Mapping):
        keyset = set(str(k) for k in data.keys())
        count_keys = {
            "alt_counts",
            "total_counts",
            "mn_matrix",
            "mn_tsv_file",
            "mn_file",
        }
        if keyset & count_keys:
            return _transform_count_modality(
                data,
                spec,
                random_state=random_state,
                spot_order=spot_order,
                spot_name_transform=spot_name_transform,
            )
    X = to_numpy(data)
    return _fit_transform_one(X, spec, random_state=random_state)


def assemble_features(
    modalities: Mapping[str, Any],
    specs: Optional[Mapping[str, ModalitySpec]] = None,
    *,
    default_n_components: int = 20,
    default_scale: bool = True,
    random_state: int = 0,
    spot_order: Optional[Sequence[str]] = None,
    spot_name_transform: Optional[Callable[[str], str]] = None,
) -> FeatureAssemblyResult:
    """Build the node feature matrix X by concatenating available modalities.

    Parameters
    ----------
    modalities:
        Dict mapping modality name -> modality input. Values can be None.

        Accepted modality input formats:
        - Standard matrix-like: (n_spots, n_features)
        - Count-style dict:
          * {"alt_counts": <N,V>, "total_counts": <N,V>}
          * {"mn_matrix": <2D m/n strings>, "axis": ...}
          * {"mn_tsv_file": "/path/to/mn.tsv[.gz]"}
    specs:
        Optional dict mapping modality name -> ModalitySpec.
    spot_order / spot_name_transform:
        Used only for count-style dict with `mn_tsv_file` to align spot columns.

    Returns
    -------
    FeatureAssemblyResult with concatenated X and per-modality dims.
    """
    specs = dict(specs) if specs is not None else {}

    X_list = []
    dims: Dict[str, int] = {}

    n_spots_ref: Optional[int] = None
    for name, data in modalities.items():
        if data is None:
            continue
        spec = specs.get(name, ModalitySpec(n_components=default_n_components, scale=default_scale))
        X_t = _fit_transform_modality(
            name,
            data,
            spec,
            random_state=random_state,
            spot_order=spot_order,
            spot_name_transform=spot_name_transform,
        )

        if X_t.ndim != 2:
            raise ValueError(f"Modality '{name}' must be 2D after transformation, got shape {X_t.shape}")
        if n_spots_ref is None:
            n_spots_ref = X_t.shape[0]
        elif X_t.shape[0] != n_spots_ref:
            raise ValueError(
                f"All modalities must have the same n_spots. '{name}' has {X_t.shape[0]} != {n_spots_ref}."
            )
        X_list.append(np.asarray(X_t, dtype=np.float32))
        dims[name] = int(X_t.shape[1])
    if not X_list:
        raise ValueError("No modalities were provided (all None). At least one matrix modality is required.")
    X_all = np.concatenate(X_list, axis=1).astype(np.float32)
    return FeatureAssemblyResult(X=X_all, per_modality_dims=dims)
