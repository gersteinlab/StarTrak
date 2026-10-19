from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.special import betaln

from .utils import detect_pixel_start, norm_pixel_name, open_text_maybe_gzip


def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "matplotlib is required for tree plotting. "
            "Install a working matplotlib build, or skip plot generation."
        ) from exc
    return plt


@dataclass
class PhyloTree:
    """Rooted tree built from embedding distances."""

    root: int
    n_leaves: int
    leaf_names: np.ndarray
    adjacency: Dict[int, List[Tuple[int, float]]]
    leaf_order: np.ndarray
    leaf_rank: np.ndarray
    interval_to_node: Mapping[Tuple[int, int, int], int]
    branch_lengths: np.ndarray
    tree_method: str
    linkage_matrix: Optional[np.ndarray] = None


@dataclass
class TreeCloneResult:
    """Output of monophyletic clone extraction on a phylogenetic tree."""

    clone_labels: np.ndarray
    distance_thresholds: np.ndarray
    clone_sizes: np.ndarray
    clone_thresholds: np.ndarray
    clone_nodes: np.ndarray
    clone_leaf_indices: List[np.ndarray]
    clone_leaf_names: List[np.ndarray]
    n_monophyletic_candidates: int
    cut_height: Optional[float]
    cut_heights: np.ndarray
    cut_segments: List[Tuple[float, np.ndarray]]
    cut_warnings: List[str]
    tree: PhyloTree
    highlight_variant: Optional[str] = None
    highlight_source_variant: Optional[str] = None
    highlight_stats: Dict[str, object] = field(default_factory=dict)


@dataclass
class TreeCloneRunResult:
    """Clone assignments and in-memory state for interactive notebook updates."""

    clone_result: TreeCloneResult
    cut_height: Optional[float]
    cut_heights: np.ndarray
    cluster_color_map: Dict[int, Tuple[float, float, float]]
    cut_warnings: List[str]
    display_clone_labels: np.ndarray = field(repr=False)
    _embedding: np.ndarray = field(repr=False)
    _spot_names: np.ndarray = field(repr=False)
    _x: np.ndarray = field(repr=False)
    _y: np.ndarray = field(repr=False)
    _tree: Optional[PhyloTree] = field(default=None, repr=False)
    _image: Optional[np.ndarray] = field(default=None, repr=False)
    _sample_id: str = field(default="sample", repr=False)
    _top_n: int = field(default=10, repr=False)
    _min_clone_size: int = field(default=20, repr=False)
    _distance_thresholds: Optional[np.ndarray] = field(default=None, repr=False)
    _n_thresholds: int = field(default=25, repr=False)
    _metric: str = field(default="euclidean", repr=False)
    _disjoint: bool = field(default=True, repr=False)
    _tree_method: str = field(default="linkage_average", repr=False)
    _linkage_method: str = field(default="average", repr=False)
    _point_size: float = field(default=10.0, repr=False)
    _alpha: float = field(default=0.90, repr=False)
    _cut_depth_plan: Optional[str] = field(default=None, repr=False)
    _select_clone: Optional[str] = field(default=None, repr=False)
    _highlight: Optional[str] = field(default=None, repr=False)
    _variant_matrix_paths: Tuple[str, ...] = field(default_factory=tuple, repr=False)

    def update_cut(
        self,
        *,
        cut_height: Optional[float] = None,
        cut_depth_plan: Optional[str] = None,
        highlight: Optional[str] = None,
        select_clone: Optional[Union[str, int, Sequence[int]]] = None,
        distance_thresholds: Optional[Sequence[float]] = None,
        top_n: Optional[int] = None,
        min_clone_size: Optional[int] = None,
        min_cluster_pixels: Optional[int] = None,
    ) -> "TreeCloneRunResult":
        """Re-run clone extraction with updated cut location."""
        if highlight is not None:
            highlight_use: Optional[str] = str(highlight).strip()
            plan_use = None if cut_depth_plan is None else str(cut_depth_plan)
            cut_height_use: Optional[float] = None
        elif cut_depth_plan is not None:
            highlight_use = self._highlight
            plan_use: Optional[str] = str(cut_depth_plan)
            cut_height_use = cut_height
        elif cut_height is not None:
            highlight_use = None
            plan_use = None
            cut_height_use = cut_height
        else:
            highlight_use = self._highlight
            plan_use = self._cut_depth_plan
            cut_height_use = cut_height

        if min_cluster_pixels is not None:
            min_size_use = int(min_cluster_pixels)
        elif min_clone_size is not None:
            min_size_use = int(min_clone_size)
        elif highlight_use is not None:
            min_size_use = 1
        else:
            min_size_use = self._min_clone_size
        distance_thresholds_use = (
            None
            if highlight_use is not None
            else (
                self._distance_thresholds
                if distance_thresholds is None
                else distance_thresholds
            )
        )

        return run_tree_clone_clustering(
            embedding=self._embedding,
            tree=self._tree,
            spot_names=self._spot_names.tolist(),
            x=self._x,
            y=self._y,
            image=self._image,
            sample_id=self._sample_id,
            top_n=int(self._top_n if top_n is None else top_n),
            min_clone_size=int(min_size_use),
            distance_thresholds=distance_thresholds_use,
            n_thresholds=int(self._n_thresholds),
            metric=self._metric,
            disjoint=bool(self._disjoint),
            tree_method=self._tree_method,
            linkage_method=self._linkage_method,
            point_size=float(self._point_size),
            alpha=float(self._alpha),
            cut_height=cut_height_use,
            cut_depth_plan=plan_use,
            highlight=highlight_use,
            select_clone=select_clone,
            variant_matrix_path=self._variant_matrix_paths,
        )

    def stress_pixel(
        self,
        pixel: Union[str, Sequence[str]],
        *,
        title: Optional[str] = None,
        point_size: Optional[float] = None,
        alpha: Optional[float] = None,
        out_path: Optional[str] = None,
    ):
        """Plot requested pixels in space and gray out the remaining pixels."""

        def _norm_pixel(value: object) -> str:
            return str(value).strip().replace("X", "_").replace("x", "_")

        if isinstance(pixel, str):
            requested_pixels = [tok.strip() for tok in str(pixel).split(",") if tok.strip()]
        else:
            requested_pixels = [str(tok).strip() for tok in pixel if str(tok).strip()]
        if not requested_pixels:
            raise ValueError("pixel must contain at least one spot id, e.g. '1x1,50x50'.")

        spot_names = np.asarray(getattr(self, "_spot_names", np.empty((0,), dtype=object)), dtype=object).reshape(-1)
        x_arr = np.asarray(getattr(self, "_x", np.empty((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        y_arr = np.asarray(getattr(self, "_y", np.empty((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        if spot_names.size == 0 or x_arr.size == 0 or y_arr.size == 0:
            raise ValueError("spatialtree does not contain spatial coordinates.")
        if not (spot_names.size == x_arr.size == y_arr.size):
            raise ValueError("spot_names, x, and y must have the same length.")

        requested_lookup = {_norm_pixel(name): str(name).strip() for name in requested_pixels}
        normalized_spot_names = np.asarray([_norm_pixel(name) for name in spot_names.tolist()], dtype=object)
        matched_mask = np.asarray(
            [str(name) in requested_lookup for name in normalized_spot_names.tolist()],
            dtype=bool,
        )
        if not bool(np.any(matched_mask)):
            raise ValueError(
                "None of the requested pixels were found in spatialtree. "
                f"Requested: {', '.join(requested_pixels)}"
            )

        found_pixels = {str(name) for name in normalized_spot_names[matched_mask].tolist()}
        missing_pixels = [requested_lookup[name] for name in requested_lookup if name not in found_pixels]
        if missing_pixels:
            warnings.warn(
                "The following pixels were not found and were skipped: "
                + ", ".join(missing_pixels),
                RuntimeWarning,
                stacklevel=2,
            )

        plt = _import_pyplot()
        fig, ax = plt.subplots(figsize=(8, 8))
        point_size_use = float(self._point_size if point_size is None else point_size)
        alpha_use = float(self._alpha if alpha is None else alpha)
        background_mask = ~matched_mask
        if bool(np.any(background_mask)):
            ax.scatter(
                x_arr[background_mask],
                y_arr[background_mask],
                s=float(point_size_use),
                c=["#B0B0B0"],
                alpha=min(float(alpha_use), 0.40),
                linewidths=0.0,
                label="other",
            )
        ax.scatter(
            x_arr[matched_mask],
            y_arr[matched_mask],
            s=max(float(point_size_use) * 2.2, float(point_size_use) + 10.0),
            c=["#E64B35"],
            alpha=min(max(float(alpha_use), 0.85), 1.0),
            edgecolors="black",
            linewidths=0.3,
            label="highlight",
        )
        if int(np.sum(matched_mask)) <= 20:
            for x_val, y_val, spot_name in zip(
                x_arr[matched_mask].tolist(),
                y_arr[matched_mask].tolist(),
                spot_names[matched_mask].tolist(),
            ):
                ax.text(
                    float(x_val),
                    float(y_val),
                    str(spot_name).replace("_", "x"),
                    fontsize=8,
                    ha="left",
                    va="bottom",
                    color="black",
                    bbox={"facecolor": "white", "alpha": 0.70, "edgecolor": "none", "pad": 1.5},
                )

        ax.invert_yaxis()
        sample_id = str(getattr(self, "_sample_id", "sample")).strip() or "sample"
        ax.set_title(title or f"{sample_id} - Stress Pixel")
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x_pixel")
        ax.set_ylabel("y_pixel")
        ax.legend(loc="upper right", frameon=False, fontsize=8, markerscale=1.6)

        if out_path is not None:
            fig.tight_layout()
            fig.savefig(out_path, dpi=220, bbox_inches="tight")

        plt.show()
        return fig, ax


def _distinct_colors(n: int) -> List[Tuple[float, float, float]]:
    if n <= 0:
        return []
    cols: List[Tuple[float, float, float]] = []
    golden = 0.6180339887498949
    h = 0.0
    sat = [0.82, 0.96, 0.70, 0.88]
    val = [0.96, 0.84, 0.74, 0.90]
    i = 0
    while len(cols) < n:
        h = (h + golden) % 1.0
        s = sat[i % len(sat)]
        v = val[(i // len(sat)) % len(val)]
        rgb = colorsys.hsv_to_rgb(h, s, v)
        cols.append((float(rgb[0]), float(rgb[1]), float(rgb[2])))
        i += 1
    return cols


def build_clone_color_map(
    clone_labels: Sequence[int],
) -> Dict[int, Tuple[float, float, float]]:
    lab = np.asarray(clone_labels, dtype=np.int64).reshape(-1)
    pos_ids = [int(v) for v in np.unique(lab).tolist() if int(v) > 0]
    pos_ids.sort()
    table = _distinct_colors(len(pos_ids))
    return {int(cid): table[i] for i, cid in enumerate(pos_ids)}


def _canonicalize_select_clone_spec(
    select_clone: Optional[Union[str, int, Sequence[int]]],
) -> Optional[str]:
    if select_clone is None:
        return None
    if isinstance(select_clone, str):
        tokens = [tok.strip() for tok in select_clone.split(",") if tok.strip()]
        return ",".join(tokens)
    elif isinstance(select_clone, (int, np.integer)):
        return str(int(select_clone))
    else:
        tokens: List[str] = []
        for tok in select_clone:
            if isinstance(tok, (list, tuple, np.ndarray)):
                group = [str(int(x)) for x in tok]
                if group:
                    tokens.append(":".join(group))
            else:
                text = str(tok).strip()
                if text:
                    tokens.append(text)
        return ",".join(tokens)


def _parse_select_clone_groups(
    select_clone: Optional[Union[str, int, Sequence[int]]],
) -> Optional[Tuple[Tuple[int, ...], ...]]:
    spec = _canonicalize_select_clone_spec(select_clone)
    if spec is None:
        return None
    if spec == "":
        return tuple()

    groups: List[Tuple[int, ...]] = []
    seen: Set[int] = set()
    for group_tok in spec.split(","):
        group_ids: List[int] = []
        for tok in str(group_tok).split(":"):
            text = str(tok).strip()
            if not text:
                continue
            cid = int(text)
            if cid in seen:
                continue
            seen.add(cid)
            group_ids.append(cid)
        if group_ids:
            groups.append(tuple(group_ids))
    return tuple(groups)


def _apply_select_clone_labels(
    clone_labels: Sequence[int],
    select_clone: Optional[Union[str, int, Sequence[int]]],
) -> Tuple[np.ndarray, Optional[Tuple[Tuple[int, ...], ...]]]:
    labels = np.asarray(clone_labels, dtype=np.int64).reshape(-1)
    groups = _parse_select_clone_groups(select_clone)
    if groups is None:
        return labels.copy(), None

    out = np.zeros(labels.shape, dtype=np.int64)
    for group in groups:
        rep = int(group[0])
        mask = np.isin(labels, np.asarray(group, dtype=np.int64))
        out[mask] = rep
    return out, groups


def _add_edge(
    adjacency: Dict[int, List[Tuple[int, float]]],
    u: int,
    v: int,
    length: float,
) -> None:
    adjacency.setdefault(u, []).append((v, float(length)))
    adjacency.setdefault(v, []).append((u, float(length)))


def _finalize_rooted_tree(
    *,
    n_leaves: int,
    leaf_names: np.ndarray,
    adjacency: Dict[int, List[Tuple[int, float]]],
    root: int,
    tree_method: str,
    linkage_matrix: Optional[np.ndarray] = None,
) -> PhyloTree:
    """Compute DFS leaf order + interval index for an already rooted tree."""
    parent: Dict[int, int] = {root: -1}
    children: Dict[int, List[int]] = {}
    stack = [root]
    while stack:
        u = stack.pop()
        ch: List[int] = []
        for v, _ in adjacency.get(u, []):
            if v == parent[u]:
                continue
            parent[v] = u
            ch.append(v)
            stack.append(v)
        children[u] = ch

    leaf_rank = np.full(n_leaves, -1, dtype=np.int64)
    leaf_order: List[int] = []
    interval_to_node: Dict[Tuple[int, int, int], int] = {}
    sys.setrecursionlimit(max(10000, 4 * n_leaves + 100))

    def _dfs_interval(node: int) -> Tuple[int, int, int]:
        if node < n_leaves:
            rid = len(leaf_order)
            leaf_rank[node] = rid
            leaf_order.append(node)
            key = (rid, rid, 1)
            interval_to_node[key] = node
            return key

        mins: List[int] = []
        maxs: List[int] = []
        counts: List[int] = []
        for c in children.get(node, []):
            cmin, cmax, ccount = _dfs_interval(c)
            mins.append(cmin)
            maxs.append(cmax)
            counts.append(ccount)
        key = (min(mins), max(maxs), int(sum(counts)))
        interval_to_node[key] = node
        return key

    _dfs_interval(root)

    branch = []
    seen = set()
    for u, nbs in adjacency.items():
        for v, w in nbs:
            a1, b1 = (u, v) if u < v else (v, u)
            if (a1, b1) in seen:
                continue
            seen.add((a1, b1))
            branch.append(float(w))

    return PhyloTree(
        root=root,
        n_leaves=n_leaves,
        leaf_names=leaf_names,
        adjacency=adjacency,
        leaf_order=np.asarray(leaf_order, dtype=np.int64),
        leaf_rank=leaf_rank,
        interval_to_node=interval_to_node,
        branch_lengths=np.asarray(branch, dtype=np.float64),
        tree_method=str(tree_method),
        linkage_matrix=linkage_matrix,
    )


def _detect_variant_matrix_pstart(header: Sequence[str]) -> int:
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
    return detect_pixel_start(header_list)


def _variant_aliases(value: object) -> Set[str]:
    raw = str(value).strip()
    if raw == "":
        return set()

    seeds = {raw}
    if "|" in raw:
        seeds.add(raw.rsplit("|", 1)[-1])

    expanded: Set[str] = set()
    for seed in seeds:
        text = str(seed).strip()
        if text == "":
            continue
        expanded.add(text)
        if "_" in text:
            expanded.add(text.replace("_", ":"))
        if ">" in text:
            expanded.add(text.replace(">", ":"))

    aliases: Set[str] = set()
    for text in expanded:
        aliases.add(text)
        aliases.add(text.upper())
        parts = text.replace(">", ":").split(":")
        if len(parts) >= 4:
            chrom = parts[0].strip()
            pos = parts[1].strip()
            ref = parts[2].strip().upper()
            alt = parts[3].strip().upper()
            chrom_nochr = re.sub(r"^chr", "", chrom, flags=re.IGNORECASE)
            chrom_tokens = {chrom, chrom_nochr, chrom.upper(), chrom_nochr.upper()}
            if chrom_nochr.upper() == "M":
                chrom_tokens.update({"MT", "chrM", "chrMT", "CHRM", "CHRMT"})
            if chrom_nochr.upper() == "MT":
                chrom_tokens.update({"M", "chrM", "chrMT", "CHRM", "CHRMT"})
            for chrom_token in chrom_tokens:
                canonical = f"{chrom_token}:{pos}:{ref}:{alt}"
                aliases.add(canonical)
                aliases.add(canonical.upper())
                aliases.add(canonical.replace(":", "_"))
                aliases.add(canonical.replace(":", "_").upper())

    return {x for x in aliases if str(x).strip() != ""}


def _variant_ids_match(row_variant: object, requested_variant: object) -> bool:
    return bool(_variant_aliases(row_variant) & _variant_aliases(requested_variant))


def _parse_variant_count_token(value: object) -> Tuple[float, float]:
    text = str(value).strip()
    if text == "":
        return 0.0, 0.0
    left, sep, right = text.partition("/")
    if sep == "" or left == "" or right == "":
        return 0.0, 0.0
    try:
        alt = float(left)
        depth = float(right)
    except ValueError:
        return 0.0, 0.0
    if not np.isfinite(alt) or not np.isfinite(depth) or depth <= 0.0:
        return 0.0, 0.0
    alt = max(0.0, min(float(alt), float(depth)))
    return float(alt), float(depth)


def _variant_col_from_header(header: Sequence[str], pstart: int) -> int:
    header_lower = [str(x).strip().lower() for x in header]
    if "variation" in header_lower:
        return int(header_lower.index("variation"))
    if "variant" in header_lower:
        return int(header_lower.index("variant"))
    if "variant_id" in header_lower:
        return int(header_lower.index("variant_id"))
    if "vcfvar" in header_lower:
        return int(header_lower.index("vcfvar"))
    return 1 if int(pstart) > 1 else 0


def _load_highlight_variant_counts_from_matrix(
    matrix_path: Union[str, os.PathLike[str]],
    requested_variant: str,
    spot_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    path = str(matrix_path)
    stream = open_text_maybe_gzip(path)
    close_fn = getattr(stream, "close", None)
    try:
        iterator = iter(stream)
        try:
            header_line = next(iterator)
        except StopIteration as exc:
            raise ValueError(f"Empty variant matrix: {path}") from exc
        header = header_line.rstrip("\n").split("\t")
        pstart = _detect_variant_matrix_pstart(header)
        if int(pstart) >= len(header):
            raise ValueError(f"Variant matrix has no spot columns: {path}")

        requested_spots = [norm_pixel_name(x) for x in spot_names]
        spot_to_out = {spot: idx for idx, spot in enumerate(requested_spots)}
        matrix_spots = [norm_pixel_name(x) for x in header[int(pstart) :]]
        matrix_to_out = np.asarray([spot_to_out.get(spot, -1) for spot in matrix_spots], dtype=np.int64)
        keep_cols = np.flatnonzero(matrix_to_out >= 0)
        if keep_cols.size < 2:
            raise ValueError(
                "Variant matrix has fewer than two spots matching the tree leaves: "
                f"{path}"
            )

        variant_col = _variant_col_from_header(header, int(pstart))
        for line in iterator:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if int(variant_col) >= len(parts):
                continue
            row_variant = str(parts[int(variant_col)]).strip()
            if row_variant == "" or not _variant_ids_match(row_variant, requested_variant):
                continue

            alt = np.zeros((len(requested_spots),), dtype=np.float64)
            depth = np.zeros((len(requested_spots),), dtype=np.float64)
            for col in keep_cols.tolist():
                token_idx = int(pstart) + int(col)
                if token_idx >= len(parts):
                    continue
                ad, dp = _parse_variant_count_token(parts[token_idx])
                if dp <= 0.0:
                    continue
                out_idx = int(matrix_to_out[int(col)])
                alt[out_idx] = float(ad)
                depth[out_idx] = float(dp)

            if float(depth.sum()) <= 0.0:
                raise ValueError(
                    f"Variant {requested_variant!r} matched {row_variant!r} in {path}, "
                    "but has zero total depth over tree leaves."
                )
            return alt, depth, row_variant, path

        raise ValueError(f"Variant {requested_variant!r} not found in {path}")
    finally:
        if callable(close_fn):
            close_fn()


def _coerce_variant_matrix_paths(
    value: Optional[Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]]]
) -> Tuple[str, ...]:
    if value is None:
        return tuple()
    if isinstance(value, (str, os.PathLike)):
        text = str(value).strip()
        return (text,) if text else tuple()
    out: List[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
    return tuple(dict.fromkeys(out))


def _load_highlight_variant_counts(
    requested_variant: str,
    spot_names: Sequence[str],
    variant_matrix_paths: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    errors: List[str] = []
    for matrix_path in variant_matrix_paths:
        if not os.path.exists(str(matrix_path)):
            errors.append(f"{matrix_path}: does not exist")
            continue
        try:
            return _load_highlight_variant_counts_from_matrix(
                matrix_path,
                requested_variant,
                spot_names,
            )
        except ValueError as exc:
            errors.append(str(exc))
    detail = "; ".join(errors[:6])
    if len(errors) > 6:
        detail += f"; ... {len(errors) - 6} more"
    raise ValueError(
        f"Could not load highlight variant {requested_variant!r} from variant matrices. "
        f"{detail}"
    )


def discover_variant_matrix_paths(
    search_root: Union[str, os.PathLike[str]],
    *,
    sample_id: Optional[str] = None,
) -> List[str]:
    """Find nearby starTrak variant matrices for notebook highlight rendering."""
    start = Path(search_root).expanduser()
    try:
        start = start.resolve()
    except OSError:
        start = start.absolute()

    roots: List[Path] = [start]
    roots.extend(list(start.parents[:5]))

    sample_tokens: List[str] = []
    if sample_id is not None and str(sample_id).strip() != "":
        sample = str(sample_id).strip()
        sample_tokens.append(sample)
        for suffix in ("_predict", "_allEvtree", "_tree"):
            if sample.endswith(suffix):
                sample_tokens.append(sample[: -len(suffix)])
        if "_" in sample:
            sample_tokens.append(sample.rsplit("_", 1)[0])
    sample_tokens.append("*")
    sample_tokens = list(dict.fromkeys([tok for tok in sample_tokens if tok]))

    preferred_suffixes = (
        "*train_somatic*.mat.gz",
        "*candidate*.mat.gz",
        "*seed_somatic*.mat.gz",
        "*RNA_var_mat*.txt.gz",
        "*RNA_var_mat*.gz",
        "*somatic*.mat.gz",
        "*.mat.gz",
    )

    found: List[str] = []

    def _add(path: Path) -> None:
        try:
            resolved = str(path.expanduser().resolve())
        except OSError:
            resolved = str(path)
        if os.path.isfile(resolved) and resolved not in found:
            found.append(resolved)

    for root in roots:
        for summary_path in root.glob("*predict_em_summary.json"):
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for key in ("somatic_matrix", "candidate_somatic_matrix", "matrix", "variant_matrix"):
                value = data.get(key)
                if not value:
                    continue
                candidate = Path(str(value)).expanduser()
                if candidate.is_absolute():
                    _add(candidate)
                    continue
                for base in [root] + roots:
                    _add(base / candidate)

    for root in roots:
        search_dirs = [root]
        for subdir in ("encode", "final", "predict", "tree_output"):
            sub = root / subdir
            if sub.is_dir():
                search_dirs.append(sub)
        for search_dir in search_dirs:
            for suffix in preferred_suffixes:
                for token in sample_tokens:
                    pattern = suffix if token == "*" else f"{token}{suffix}"
                    for path in sorted(search_dir.glob(pattern)):
                        _add(path)

    def _matrix_priority(path_text: str) -> Tuple[int, int, str]:
        lower = os.path.basename(str(path_text)).lower()
        if "train_somatic" in lower:
            priority = 0
        elif "seed_somatic" in lower:
            priority = 1
        elif "candidate" in lower:
            priority = 2
        elif "rna_var_mat" in lower:
            priority = 3
        elif "somatic" in lower:
            priority = 4
        else:
            priority = 9
        try:
            size = int(os.path.getsize(path_text))
        except OSError:
            size = 10**18
        return int(priority), int(size), str(path_text)

    return sorted(found, key=_matrix_priority)


def _tree_parent_children_postorder(
    tree: PhyloTree,
) -> Tuple[Dict[int, int], Dict[int, List[int]], List[int]]:
    root = int(tree.root)
    parent: Dict[int, int] = {root: -1}
    children: Dict[int, List[int]] = {}
    stack = [root]
    preorder: List[int] = []
    while stack:
        node = int(stack.pop())
        preorder.append(node)
        child_list: List[int] = []
        for nxt, _ in tree.adjacency.get(node, []):
            nxt_i = int(nxt)
            if nxt_i == parent[node]:
                continue
            parent[nxt_i] = node
            child_list.append(nxt_i)
        children[node] = child_list
        for child in reversed(child_list):
            stack.append(int(child))
    return parent, children, preorder[::-1]


def _log_beta_binom_marginal(
    alt_sum: float,
    ref_sum: float,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> float:
    return float(betaln(float(alt_sum) + float(alpha), float(ref_sum) + float(beta)) - betaln(float(alpha), float(beta)))


def _score_highlight_variant_on_tree(
    *,
    alt: np.ndarray,
    depth: np.ndarray,
    tree: PhyloTree,
    parent: Mapping[int, int],
    children: Mapping[int, Sequence[int]],
    postorder: Sequence[int],
    min_clone_size: int,
) -> Tuple[int, Dict[str, object]]:
    alt_arr = np.asarray(alt, dtype=np.float64).reshape(-1)
    depth_arr = np.asarray(depth, dtype=np.float64).reshape(-1)
    if alt_arr.size != int(tree.n_leaves) or depth_arr.size != int(tree.n_leaves):
        raise ValueError("highlight variant counts must match tree leaves.")

    ref_arr = np.maximum(depth_arr - alt_arr, 0.0)
    covered = (depth_arr > 0.0).astype(np.int64)
    n_nodes = max(
        int(max(tree.adjacency.keys())) + 1 if tree.adjacency else 0,
        int(tree.root) + 1,
        2 * int(tree.n_leaves) - 1,
    )

    subtree_alt = np.zeros((n_nodes,), dtype=np.float64)
    subtree_ref = np.zeros((n_nodes,), dtype=np.float64)
    subtree_cov = np.zeros((n_nodes,), dtype=np.int64)
    subtree_size = np.zeros((n_nodes,), dtype=np.int64)
    subtree_alt[: int(tree.n_leaves)] = alt_arr
    subtree_ref[: int(tree.n_leaves)] = ref_arr
    subtree_cov[: int(tree.n_leaves)] = covered
    subtree_size[: int(tree.n_leaves)] = 1

    for node in postorder:
        node_i = int(node)
        if node_i < int(tree.n_leaves):
            continue
        for child in children.get(node_i, []):
            child_i = int(child)
            subtree_alt[node_i] += float(subtree_alt[child_i])
            subtree_ref[node_i] += float(subtree_ref[child_i])
            subtree_cov[node_i] += int(subtree_cov[child_i])
            subtree_size[node_i] += int(subtree_size[child_i])

    total_alt = float(subtree_alt[int(tree.root)])
    total_ref = float(subtree_ref[int(tree.root)])
    total_depth = float(total_alt + total_ref)
    total_cov = int(subtree_cov[int(tree.root)])
    if total_alt <= 0.0 or total_ref <= 0.0 or total_depth <= 0.0:
        raise ValueError("highlight variant needs positive alt and ref/depth support on the tree.")

    null_ll = _log_beta_binom_marginal(total_alt, total_ref)
    min_size = max(1, int(min_clone_size))
    rows: List[Tuple[float, float, float, int, Dict[str, object]]] = []
    for node, par in parent.items():
        node_i = int(node)
        if int(par) < 0:
            continue
        inside_size = int(subtree_size[node_i])
        if inside_size < min_size or inside_size >= int(tree.n_leaves):
            continue
        inside_alt = float(subtree_alt[node_i])
        inside_ref = float(subtree_ref[node_i])
        outside_alt = float(total_alt - inside_alt)
        outside_ref = float(total_ref - inside_ref)
        inside_den = inside_alt + inside_ref
        outside_den = outside_alt + outside_ref
        if inside_den <= 0.0 or outside_den <= 0.0:
            continue
        inside_af = float(inside_alt / inside_den)
        outside_af = float(outside_alt / outside_den)
        if inside_af <= outside_af:
            continue
        ll_alt = (
            _log_beta_binom_marginal(inside_alt, inside_ref)
            + _log_beta_binom_marginal(outside_alt, outside_ref)
        )
        llr = max(0.0, float(ll_alt - null_ll))
        penalty = 0.5 * float(np.log(total_depth + 1.0))
        outside_ratio = outside_af / max(inside_af, 1e-8)
        homoplasy_penalty = max(0.0, outside_ratio - 0.25)
        margin = float(llr - penalty - homoplasy_penalty)
        delta_af = float(inside_af - outside_af)
        stats: Dict[str, object] = {
            "best_node": int(node_i),
            "best_branch_size": int(inside_size),
            "inside_alt": float(inside_alt),
            "inside_depth": float(inside_den),
            "outside_alt": float(outside_alt),
            "outside_depth": float(outside_den),
            "inside_af": float(inside_af),
            "outside_af": float(outside_af),
            "inside_covered_spots": int(subtree_cov[node_i]),
            "outside_covered_spots": int(total_cov - int(subtree_cov[node_i])),
            "llr": float(llr),
            "penalty": float(penalty),
            "llr_margin": float(margin),
        }
        rows.append((margin, llr, delta_af, inside_size, stats))

    if not rows:
        raise ValueError(
            "No enriched monophyletic clade found for highlight variant under "
            f"min_clone_size={int(min_clone_size)}."
        )

    rows.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    best_stats = dict(rows[0][4])
    best_stats["n_scored_clades"] = int(len(rows))
    second_margin = float(rows[1][0]) if len(rows) > 1 else float("-inf")
    best_stats["delta_to_second"] = float(rows[0][0] - second_margin) if np.isfinite(second_margin) else float(rows[0][0])
    return int(best_stats["best_node"]), best_stats


def _leaf_sets_by_node(
    tree: PhyloTree,
    children: Mapping[int, Sequence[int]],
    postorder: Sequence[int],
) -> Dict[int, np.ndarray]:
    leaves: Dict[int, np.ndarray] = {}
    for node in postorder:
        node_i = int(node)
        if node_i < int(tree.n_leaves):
            leaves[node_i] = np.asarray([node_i], dtype=np.int64)
            continue
        parts = [leaves[int(child)] for child in children.get(node_i, []) if int(child) in leaves]
        if parts:
            leaves[node_i] = np.concatenate(parts).astype(np.int64, copy=False)
        else:
            leaves[node_i] = np.empty((0,), dtype=np.int64)
    return leaves


def _node_heights_from_leaves(
    tree: PhyloTree,
    children: Mapping[int, Sequence[int]],
    postorder: Sequence[int],
) -> Dict[int, float]:
    edge_len: Dict[Tuple[int, int], float] = {}
    for node, nbs in tree.adjacency.items():
        for nxt, length in nbs:
            edge_len[(int(node), int(nxt))] = float(length)

    heights: Dict[int, float] = {}
    for node in postorder:
        node_i = int(node)
        child_list = [int(child) for child in children.get(node_i, [])]
        if not child_list:
            heights[node_i] = 0.0
            continue
        heights[node_i] = max(
            float(edge_len.get((node_i, child), edge_len.get((child, node_i), 0.0)))
            + float(heights.get(child, 0.0))
            for child in child_list
        )
    return heights


def _order_tree_with_node_leftmost(
    tree: PhyloTree,
    highlight_node: int,
    parent: Mapping[int, int],
    children: Mapping[int, Sequence[int]],
) -> PhyloTree:
    node = int(highlight_node)
    path_child_for_parent: Dict[int, int] = {}
    while node in parent and int(parent[node]) >= 0:
        par = int(parent[node])
        path_child_for_parent[par] = node
        node = par

    all_nodes: Set[int] = set(int(k) for k in tree.adjacency.keys())
    for nbs in tree.adjacency.values():
        for nxt, _ in nbs:
            all_nodes.add(int(nxt))
    for leaf in range(int(tree.n_leaves)):
        all_nodes.add(int(leaf))

    edge_len: Dict[Tuple[int, int], float] = {}
    for src, nbs in tree.adjacency.items():
        for dst, length in nbs:
            edge_len[(int(src), int(dst))] = float(length)

    new_adj: Dict[int, List[Tuple[int, float]]] = {int(node_id): [] for node_id in all_nodes}

    def _add_ordered_edge(src: int, dst: int) -> None:
        length = edge_len.get((int(src), int(dst)), edge_len.get((int(dst), int(src)), 0.0))
        _add_edge(new_adj, int(src), int(dst), float(length))

    def _walk(src: int) -> None:
        child_list = [int(child) for child in children.get(int(src), [])]
        if int(src) in path_child_for_parent:
            target = int(path_child_for_parent[int(src)])
            child_list = [target] + [child for child in child_list if int(child) != target]
        for child in child_list:
            _add_ordered_edge(int(src), int(child))
            _walk(int(child))

    _walk(int(tree.root))
    return _finalize_rooted_tree(
        n_leaves=int(tree.n_leaves),
        leaf_names=np.asarray(tree.leaf_names, dtype=object),
        adjacency=new_adj,
        root=int(tree.root),
        tree_method=str(tree.tree_method),
        linkage_matrix=None,
    )


def cluster_tree_highlight_variant(
    *,
    tree: PhyloTree,
    spot_names: Sequence[str],
    highlight: str,
    variant_matrix_path: Optional[Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]]] = None,
    min_clone_size: int = 20,
) -> TreeCloneResult:
    """Assign clone labels from a variant-enriched clade and its sister clades."""
    highlight_text = str(highlight).strip()
    if highlight_text == "":
        raise ValueError("highlight must be a non-empty variant id.")
    if len(spot_names) != int(tree.n_leaves):
        raise ValueError("spot_names length must equal tree leaf count.")
    if [str(v) for v in spot_names] != [str(v) for v in tree.leaf_names.tolist()]:
        raise ValueError("spot_names must match tree.leaf_names order.")

    matrix_paths = _coerce_variant_matrix_paths(variant_matrix_path)
    if not matrix_paths:
        raise ValueError(
            "highlight requires variant_matrix_path. In package notebooks this is "
            "set automatically from nearby starTrak matrix outputs."
        )

    alt, depth, source_variant, source_path = _load_highlight_variant_counts(
        highlight_text,
        spot_names,
        matrix_paths,
    )
    parent, children, postorder = _tree_parent_children_postorder(tree)
    best_node, stats = _score_highlight_variant_on_tree(
        alt=alt,
        depth=depth,
        tree=tree,
        parent=parent,
        children=children,
        postorder=postorder,
        min_clone_size=int(min_clone_size),
    )
    leaf_sets = _leaf_sets_by_node(tree, children, postorder)
    heights = _node_heights_from_leaves(tree, children, postorder)

    labels = np.zeros((int(tree.n_leaves),), dtype=np.int32)
    clone_nodes: List[int] = []
    clone_leaf_indices: List[np.ndarray] = []
    clone_leaf_names: List[np.ndarray] = []
    clone_sizes: List[int] = []
    clone_thresholds: List[float] = []

    def _append_clone(node_ids: Sequence[int], node_id_for_summary: int) -> None:
        parts = [leaf_sets[int(node)] for node in node_ids if int(node) in leaf_sets]
        if not parts:
            return
        leaves = np.unique(np.concatenate(parts).astype(np.int64, copy=False))
        if leaves.size == 0:
            return
        cid = len(clone_nodes) + 1
        labels[leaves] = int(cid)
        clone_nodes.append(int(node_id_for_summary))
        clone_leaf_indices.append(leaves)
        clone_leaf_names.append(np.asarray(tree.leaf_names, dtype=object)[leaves])
        clone_sizes.append(int(leaves.size))
        if int(node_id_for_summary) >= 0:
            clone_thresholds.append(float(heights.get(int(node_id_for_summary), np.nan)))
        else:
            clone_thresholds.append(float("nan"))

    current = int(best_node)
    _append_clone([current], current)
    while current in parent and int(parent[current]) >= 0:
        par = int(parent[current])
        sister_nodes = [int(child) for child in children.get(par, []) if int(child) != current]
        if sister_nodes:
            summary_node = int(sister_nodes[0]) if len(sister_nodes) == 1 else -1
            _append_clone(sister_nodes, summary_node)
        current = par

    ordered_tree = _order_tree_with_node_leftmost(tree, best_node, parent, children)
    stats = dict(stats)
    stats["requested_variant"] = highlight_text
    stats["source_variant"] = source_variant
    stats["source_matrix"] = source_path
    stats["clone_count"] = int(len(clone_nodes))

    return TreeCloneResult(
        clone_labels=labels,
        distance_thresholds=np.asarray([], dtype=np.float64),
        clone_sizes=np.asarray(clone_sizes, dtype=np.int64),
        clone_thresholds=np.asarray(clone_thresholds, dtype=np.float64),
        clone_nodes=np.asarray(clone_nodes, dtype=np.int64),
        clone_leaf_indices=clone_leaf_indices,
        clone_leaf_names=clone_leaf_names,
        n_monophyletic_candidates=int(stats.get("n_scored_clades", 0)),
        cut_height=None,
        cut_heights=np.asarray([], dtype=np.float64),
        cut_segments=[],
        cut_warnings=[],
        tree=ordered_tree,
        highlight_variant=highlight_text,
        highlight_source_variant=str(source_variant),
        highlight_stats=stats,
    )


def _linkage_tree_from_embedding(
    embedding: np.ndarray,
    *,
    leaf_names: Optional[Sequence[str]] = None,
    metric: str = "euclidean",
    linkage_method: str = "average",
) -> PhyloTree:
    """Build rooted tree from scipy linkage (fast C implementation)."""
    Z = np.asarray(embedding, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError("embedding must be a 2D array.")
    n = int(Z.shape[0])
    if n < 2:
        raise ValueError("Need at least two leaves.")

    if leaf_names is None:
        leaf_names_arr = np.asarray([str(i) for i in range(n)], dtype=object)
    else:
        leaf_names_arr = np.asarray(list(leaf_names), dtype=object)
        if leaf_names_arr.shape[0] != n:
            raise ValueError("leaf_names length must match embedding rows.")

    condensed = pdist(Z, metric=metric)
    if metric == "correlation":
        condensed = np.nan_to_num(condensed, nan=0.0, posinf=1.0, neginf=0.0)
    else:
        condensed = np.nan_to_num(condensed, nan=0.0, posinf=0.0, neginf=0.0)
    L = linkage(condensed, method=linkage_method)

    n_nodes = 2 * n - 1
    root = 2 * n - 2
    heights = np.zeros((n_nodes,), dtype=np.float64)
    adjacency: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(n_nodes)}

    for i, row in enumerate(L):
        left = int(row[0])
        right = int(row[1])
        parent = n + i
        h = float(row[2])
        heights[parent] = h

        bl_left = max(0.0, h - heights[left])
        bl_right = max(0.0, h - heights[right])
        _add_edge(adjacency, parent, left, bl_left)
        _add_edge(adjacency, parent, right, bl_right)

    return _finalize_rooted_tree(
        n_leaves=n,
        leaf_names=leaf_names_arr,
        adjacency=adjacency,
        root=root,
        tree_method=f"linkage_{linkage_method}",
        linkage_matrix=np.asarray(L, dtype=np.float64),
    )


def _default_cut_thresholds(branch_lengths: np.ndarray, n_thresholds: int) -> np.ndarray:
    n_thresholds = max(int(n_thresholds), 2)
    b = np.asarray(branch_lengths, dtype=np.float64)
    b = b[np.isfinite(b)]
    b = b[b > 0]
    if b.size == 0:
        return np.asarray([0.0], dtype=np.float64)

    bmin = float(np.min(b))
    bmax = float(np.max(b))
    if bmax <= bmin:
        return np.asarray([bmin], dtype=np.float64)
    t = np.linspace(bmin, bmax, n_thresholds)
    t = np.unique(np.asarray(t, dtype=np.float64))
    return t


def _resolve_cut_thresholds(
    *,
    branch_lengths: np.ndarray,
    distance_thresholds: Optional[Sequence[float]],
    n_thresholds: int,
    cut_height: Optional[float],
) -> Tuple[np.ndarray, Optional[float]]:
    if cut_height is not None:
        t = float(cut_height)
        return np.asarray([t], dtype=np.float64), t

    if distance_thresholds is not None:
        thresholds = np.asarray(list(distance_thresholds), dtype=np.float64)
        thresholds = thresholds[np.isfinite(thresholds)]
        thresholds = np.unique(thresholds)
        if thresholds.size == 0:
            raise ValueError("distance_thresholds is empty after filtering finite values.")
        one = float(thresholds[0]) if thresholds.size == 1 else None
        return thresholds, one

    thresholds = _default_cut_thresholds(branch_lengths, n_thresholds=n_thresholds)
    return thresholds, None


def _monophy_node_id(tree: PhyloTree, leaf_ids: np.ndarray) -> Optional[int]:
    if leaf_ids.size == 0:
        return None
    ranks = np.sort(tree.leaf_rank[leaf_ids])
    lo = int(ranks[0])
    hi = int(ranks[-1])
    cnt = int(leaf_ids.size)
    if hi - lo + 1 != cnt:
        return None
    node = tree.interval_to_node.get((lo, hi, cnt))
    if node is None:
        return None
    return int(node)


def _cluster_sort_key(tree: PhyloTree, leaf_ids: np.ndarray) -> int:
    return int(np.min(tree.leaf_rank[leaf_ids]))


def _prepare_rooted_tree_metadata(
    tree: PhyloTree,
) -> Tuple[
    Dict[int, int],
    Dict[int, List[int]],
    List[int],
    Dict[int, Tuple[int, int, int]],
    Dict[int, float],
]:
    root = int(tree.root)
    parent: Dict[int, int] = {root: -1}
    edge_to_parent: Dict[int, float] = {root: 0.0}
    children: Dict[int, List[int]] = {}
    stack = [root]
    order: List[int] = []

    while stack:
        node = int(stack.pop())
        order.append(node)
        child_list: List[int] = []
        for nxt, length in tree.adjacency.get(node, []):
            nxt_i = int(nxt)
            if nxt_i == parent[node]:
                continue
            parent[nxt_i] = node
            edge_to_parent[nxt_i] = float(length)
            child_list.append(nxt_i)
            stack.append(nxt_i)
        children[node] = child_list

    postorder = order[::-1]
    node_to_interval: Dict[int, Tuple[int, int, int]] = {}
    node_height: Dict[int, float] = {}

    for node in postorder:
        node_i = int(node)
        child_list = children.get(node_i, [])
        if not child_list:
            rank = int(tree.leaf_rank[node_i])
            node_to_interval[node_i] = (rank, rank, 1)
            node_height[node_i] = 0.0
            continue

        child_intervals = [node_to_interval[int(child)] for child in child_list]
        node_to_interval[node_i] = (
            int(min(interval[0] for interval in child_intervals)),
            int(max(interval[1] for interval in child_intervals)),
            int(sum(interval[2] for interval in child_intervals)),
        )
        node_height[node_i] = max(
            float(edge_to_parent.get(int(child), 0.0)) + float(node_height[int(child)])
            for child in child_list
        )

    for node, child_list in children.items():
        child_list.sort(
            key=lambda child: node_to_interval.get(int(child), (10**12, 10**12, 10**12))[0]
        )

    return parent, children, postorder, node_to_interval, node_height


def _rooted_tree_cut_heights(tree: PhyloTree) -> np.ndarray:
    _, _, _, node_to_interval, node_height = _prepare_rooted_tree_metadata(tree)
    values = []
    for node, height in node_height.items():
        _, _, cnt = node_to_interval[int(node)]
        if int(cnt) <= 1 or int(cnt) >= int(tree.n_leaves):
            continue
        if float(height) > 0.0 and np.isfinite(float(height)):
            values.append(float(height))
    if not values:
        return np.asarray([0.0], dtype=np.float64)
    return np.unique(np.asarray(values, dtype=np.float64))


def _partition_subset_by_cut(
    tree: PhyloTree,
    *,
    all_cluster_ids: np.ndarray,
    subset_leaf_ids: np.ndarray,
    cut_height: float,
    min_clone_size: int,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    sub = np.asarray(subset_leaf_ids, dtype=np.int64)
    if sub.size == 0:
        return out

    local_ids = np.unique(all_cluster_ids[sub])
    for cid in local_ids.tolist():
        leaf_ids = sub[all_cluster_ids[sub] == int(cid)]
        cnt = int(leaf_ids.size)
        if cnt < int(min_clone_size):
            continue
        node_id = _monophy_node_id(tree, leaf_ids)
        if node_id is None:
            continue
        out.append(
            {
                "leaf_ids": np.sort(leaf_ids).astype(np.int64),
                "size": cnt,
                "threshold": float(cut_height),
                "node_id": int(node_id),
            }
        )

    out.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]
    return out


def _leaf_ids_for_node_interval(
    tree: PhyloTree,
    node_to_interval: Mapping[int, Tuple[int, int, int]],
    node_id: int,
) -> np.ndarray:
    lo, hi, _ = node_to_interval[int(node_id)]
    return np.asarray(tree.leaf_order[int(lo) : int(hi) + 1], dtype=np.int64)


def _partition_rooted_node_by_cut(
    tree: PhyloTree,
    *,
    subtree_node_id: int,
    cut_height: float,
    min_clone_size: int,
    children: Mapping[int, List[int]],
    node_to_interval: Mapping[int, Tuple[int, int, int]],
    node_height: Mapping[int, float],
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    stack = [int(subtree_node_id)]

    while stack:
        node_i = int(stack.pop())
        node_h = float(node_height.get(node_i, 0.0))
        if node_h <= float(cut_height):
            leaf_ids = _leaf_ids_for_node_interval(tree, node_to_interval, node_i)
            cnt = int(leaf_ids.size)
            if cnt >= int(min_clone_size):
                out.append(
                    {
                        "leaf_ids": leaf_ids,
                        "size": cnt,
                        "threshold": float(cut_height),
                        "node_id": int(node_i),
                    }
                )
            continue

        child_list = children.get(node_i, [])
        if not child_list:
            continue
        for child in reversed(child_list):
            stack.append(int(child))

    out.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]
    return out


def _collect_uncovered_monophyletic_candidates(
    tree: PhyloTree,
    selected: Sequence[Dict[str, object]],
    *,
    min_clone_size: int,
) -> List[Dict[str, object]]:
    n = int(tree.n_leaves)
    if n <= 1 or len(selected) == 0:
        return []

    selected_mask = np.zeros((n,), dtype=bool)
    for c in selected:
        selected_mask[np.asarray(c["leaf_ids"], dtype=np.int64)] = True

    _, children, _, node_to_interval, node_height = _prepare_rooted_tree_metadata(tree)
    out: List[Dict[str, object]] = []
    stack = [int(tree.root)]

    while stack:
        node_i = int(stack.pop())
        lo, hi, cnt = node_to_interval[int(node_i)]
        leaf_ids = np.asarray(tree.leaf_order[int(lo) : int(hi) + 1], dtype=np.int64)
        covered = selected_mask[leaf_ids]
        if bool(np.all(covered)):
            continue
        if not bool(np.any(covered)):
            if int(cnt) >= int(min_clone_size):
                out.append(
                    {
                        "leaf_ids": leaf_ids,
                        "size": int(cnt),
                        "threshold": float(node_height.get(int(node_i), 0.0)),
                        "node_id": int(node_i),
                    }
                )
            continue
        for child in reversed(children.get(int(node_i), [])):
            stack.append(int(child))

    out.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]
    return out


def _parse_cut_depth_plan_stage(chunk: str) -> List[Tuple[object, float]]:
    assigns: List[Tuple[object, float]] = []
    toks = [t.strip() for t in str(chunk).split(",") if t.strip()]
    for tok in toks:
        if "-" not in tok:
            raise ValueError(
                "Each assignment must be 'cluster-cut', e.g. '1-21' or 'R-10'."
            )
        left, right = tok.split("-", 1)
        sel_raw = left.strip().upper()
        if sel_raw in {"L", "R"}:
            selector: object = sel_raw
        else:
            selector = int(sel_raw)
            if int(selector) <= 0:
                raise ValueError("Cluster index in cut_depth_plan must be >= 1.")
        cutv = float(right.strip())
        assigns.append((selector, cutv))
    return assigns


def _parse_cut_depth_plan(
    cut_depth_plan: str,
) -> Tuple[float, List[List[Tuple[object, float]]]]:
    plan = str(cut_depth_plan).strip()
    if not plan:
        raise ValueError("cut_depth_plan is empty.")

    chunks = [c.strip() for c in plan.split(":") if c.strip()]
    if len(chunks) == 0:
        raise ValueError("Invalid cut_depth_plan.")

    first_cut = float(chunks[0])
    stages: List[List[Tuple[object, float]]] = []
    for ch in chunks[1:]:
        stages.append(_parse_cut_depth_plan_stage(ch))

    return first_cut, stages


def _parse_existing_cluster_cut_depth_plan(
    cut_depth_plan: str,
) -> Tuple[Optional[float], List[List[Tuple[object, float]]]]:
    plan = str(cut_depth_plan).strip()
    if not plan:
        raise ValueError("cut_depth_plan is empty.")

    chunks = [c.strip() for c in plan.split(":") if c.strip()]
    if len(chunks) == 0:
        raise ValueError("Invalid cut_depth_plan.")

    first_cut: Optional[float]
    try:
        first_cut = float(chunks[0])
        stage_chunks = chunks[1:]
    except ValueError:
        first_cut = None
        stage_chunks = chunks

    stages = [_parse_cut_depth_plan_stage(ch) for ch in stage_chunks]
    return first_cut, stages


def _cut_plan_display_selector_map(
    tree: PhyloTree,
    snapshot: Sequence[Dict[str, object]],
    *,
    min_clone_size: int,
) -> Tuple[Dict[int, int], int]:
    _ = min_clone_size
    display_candidates: List[Dict[str, object]] = []
    for idx, c in enumerate(snapshot):
        item = {
            "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64),
            "size": int(c["size"]),
            "threshold": float(c["threshold"]),
            "node_id": int(c["node_id"]),
            "_snapshot_idx": int(idx),
        }
        display_candidates.append(item)

    display_candidates.sort(
        key=lambda c: _cluster_sort_key(
            tree,
            np.asarray(c["leaf_ids"], dtype=np.int64),
        )
    )
    display_to_snapshot: Dict[int, int] = {}
    for display_id, c in enumerate(display_candidates, start=1):
        idx = c.get("_snapshot_idx")
        display_to_snapshot[int(display_id)] = int(idx)
    return display_to_snapshot, len(display_candidates)


def _apply_cut_depth_plan_rooted(
    tree: PhyloTree,
    *,
    cut_depth_plan: str,
    min_clone_size: int,
) -> Tuple[List[Dict[str, object]], np.ndarray, List[Tuple[float, np.ndarray]], List[str]]:
    n = int(tree.n_leaves)
    first_cut, stages = _parse_cut_depth_plan(cut_depth_plan)
    cut_warnings: List[str] = []

    def _warn(msg: str) -> None:
        cut_warnings.append(str(msg))
        warnings.warn(str(msg), RuntimeWarning, stacklevel=2)

    parent, children, _, node_to_interval, node_height = _prepare_rooted_tree_metadata(tree)
    clusters = _partition_rooted_node_by_cut(
        tree,
        subtree_node_id=int(tree.root),
        cut_height=float(first_cut),
        min_clone_size=int(min_clone_size),
        children=children,
        node_to_interval=node_to_interval,
        node_height=node_height,
    )
    clusters.extend(
        _collect_uncovered_monophyletic_candidates(
            tree,
            clusters,
            min_clone_size=int(min_clone_size),
        )
    )
    clusters.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]

    used_cut_heights = [float(first_cut)]
    cut_segments: List[Tuple[float, np.ndarray]] = [
        (float(first_cut), np.arange(n, dtype=np.int64))
    ]

    for stage_i, assigns in enumerate(stages, start=2):
        if len(clusters) == 0:
            _warn(
                f"cut_depth_plan stage {stage_i}: no clusters left to cut; stage ignored."
            )
            break
        if len(assigns) == 0:
            continue

        snapshot = [
            {
                "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64),
                "size": int(c["size"]),
                "threshold": float(c["threshold"]),
                "node_id": int(c["node_id"]),
            }
            for c in clusters
        ]

        k = len(snapshot)
        display_to_idx, n_display = _cut_plan_display_selector_map(
            tree,
            snapshot,
            min_clone_size=int(min_clone_size),
        )
        resolved_map: Dict[int, float] = {}
        for sel, h in assigns:
            if isinstance(sel, str):
                su = sel.upper()
                if su == "L":
                    idx = 0
                elif su == "R":
                    idx = k - 1
                else:
                    _warn(
                        f"cut_depth_plan stage {stage_i}: unsupported selector {sel!r}; ignored."
                    )
                    continue
            else:
                display_id = int(sel)
                if display_id in display_to_idx:
                    idx = int(display_to_idx[display_id])
                else:
                    cuttable = ",".join(str(i) for i in sorted(display_to_idx))
                    _warn(
                        f"cut_depth_plan stage {stage_i}: displayed clone {display_id} out of range "
                        f"(displayed clone ids: 1..{n_display}; cuttable clone ids: {cuttable}); ignored."
                    )
                    continue
            if idx < 0 or idx >= k:
                _warn(
                    f"cut_depth_plan stage {stage_i}: internal cluster index {idx + 1} out of range "
                    f"(available: 1..{k}); ignored."
                )
                continue
            if idx in resolved_map:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cluster {idx + 1} assigned multiple times; "
                    "last cut value is used."
                )
            resolved_map[int(idx)] = float(h)

        resolved: List[Tuple[int, float]] = [(idx, h) for idx, h in resolved_map.items()]
        if len(resolved) == 0:
            _warn(
                f"cut_depth_plan stage {stage_i}: no valid target clusters after parsing; stage ignored."
            )
            continue

        target_map = {idx: float(h) for idx, h in resolved}
        next_clusters: List[Dict[str, object]] = []

        for idx in range(k):
            parent_cluster = snapshot[idx]
            if idx not in target_map:
                next_clusters.append(parent_cluster)
                continue

            h = float(target_map[idx])
            node_id = int(parent_cluster["node_id"])
            node_h = float(node_height.get(node_id, 0.0))
            if h >= node_h:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} is not below parent "
                    f"cluster height={float(node_h):.4g} for cluster {idx + 1}; keep original cluster."
                )
                next_clusters.append(parent_cluster)
                continue

            parts = _partition_rooted_node_by_cut(
                tree,
                subtree_node_id=node_id,
                cut_height=h,
                min_clone_size=int(min_clone_size),
                children=children,
                node_to_interval=node_to_interval,
                node_height=node_height,
            )
            if len(parts) == 0:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} generated only clusters smaller than "
                    f"min_clone_size={int(min_clone_size)}; keep original cluster."
                )
                next_clusters.append(parent_cluster)
                continue
            if len(parts) == 1 and np.array_equal(
                np.asarray(parts[0]["leaf_ids"], dtype=np.int64),
                np.asarray(parent_cluster["leaf_ids"], dtype=np.int64),
            ):
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} did not split cluster {idx + 1}; "
                    "keep original cluster."
                )
                next_clusters.append(parent_cluster)
                continue

            next_clusters.extend(parts)
            used_cut_heights.append(h)
            next_leaf_ids = np.asarray(parent_cluster["leaf_ids"], dtype=np.int64)
            cut_segments.append((h, next_leaf_ids.copy()))

        clusters = next_clusters
        clusters.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]

    return (
        clusters,
        np.asarray(used_cut_heights, dtype=np.float64),
        cut_segments,
        cut_warnings,
    )


def _apply_cut_depth_plan(
    tree: PhyloTree,
    *,
    cut_depth_plan: str,
    min_clone_size: int,
) -> Tuple[List[Dict[str, object]], np.ndarray, List[Tuple[float, np.ndarray]], List[str]]:
    if tree.linkage_matrix is None:
        return _apply_cut_depth_plan_rooted(
            tree,
            cut_depth_plan=cut_depth_plan,
            min_clone_size=min_clone_size,
        )

    n = int(tree.n_leaves)
    first_cut, stages = _parse_cut_depth_plan(cut_depth_plan)
    cut_warnings: List[str] = []

    def _warn(msg: str) -> None:
        cut_warnings.append(str(msg))
        warnings.warn(str(msg), RuntimeWarning, stacklevel=2)

    all_cluster_ids = fcluster(tree.linkage_matrix, t=float(first_cut), criterion="distance")

    clusters = _partition_subset_by_cut(
        tree,
        all_cluster_ids=all_cluster_ids,
        subset_leaf_ids=np.arange(n, dtype=np.int64),
        cut_height=float(first_cut),
        min_clone_size=int(min_clone_size),
    )
    clusters.extend(
        _collect_uncovered_monophyletic_candidates(
            tree,
            clusters,
            min_clone_size=int(min_clone_size),
        )
    )
    clusters.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]

    used_cut_heights = [float(first_cut)]
    cut_segments: List[Tuple[float, np.ndarray]] = [
        (float(first_cut), np.arange(n, dtype=np.int64))
    ]

    for stage_i, assigns in enumerate(stages, start=2):
        if len(clusters) == 0:
            _warn(
                f"cut_depth_plan stage {stage_i}: no clusters left to cut; stage ignored."
            )
            break
        if len(assigns) == 0:
            continue

        snapshot = [
            {
                "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64),
                "size": int(c["size"]),
                "threshold": float(c["threshold"]),
                "node_id": int(c["node_id"]),
            }
            for c in clusters
        ]

        k = len(snapshot)
        display_to_idx, n_display = _cut_plan_display_selector_map(
            tree,
            snapshot,
            min_clone_size=int(min_clone_size),
        )
        resolved_map: Dict[int, float] = {}
        for sel, h in assigns:
            if isinstance(sel, str):
                su = sel.upper()
                if su == "L":
                    idx = 0
                elif su == "R":
                    idx = k - 1
                else:
                    _warn(
                        f"cut_depth_plan stage {stage_i}: unsupported selector {sel!r}; ignored."
                    )
                    continue
            else:
                display_id = int(sel)
                if display_id in display_to_idx:
                    idx = int(display_to_idx[display_id])
                else:
                    cuttable = ",".join(str(i) for i in sorted(display_to_idx))
                    _warn(
                        f"cut_depth_plan stage {stage_i}: displayed clone {display_id} out of range "
                        f"(displayed clone ids: 1..{n_display}; cuttable clone ids: {cuttable}); ignored."
                    )
                    continue
            if idx < 0 or idx >= k:
                _warn(
                    f"cut_depth_plan stage {stage_i}: internal cluster index {idx + 1} out of range "
                    f"(available: 1..{k}); ignored."
                )
                continue
            if idx in resolved_map:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cluster {idx + 1} assigned multiple times; "
                    "last cut value is used."
                )
            resolved_map[int(idx)] = float(h)

        resolved: List[Tuple[int, float]] = [(idx, h) for idx, h in resolved_map.items()]
        if len(resolved) == 0:
            _warn(
                f"cut_depth_plan stage {stage_i}: no valid target clusters after parsing; stage ignored."
            )
            continue
        target_map = {idx: float(h) for idx, h in resolved}
        next_clusters: List[Dict[str, object]] = []

        for idx in range(k):
            parent = snapshot[idx]
            if idx not in target_map:
                next_clusters.append(parent)
                continue

            h = float(target_map[idx])
            leaf_ids = np.asarray(parent["leaf_ids"], dtype=np.int64)
            node_id = int(parent["node_id"])
            node_h = 0.0 if node_id < n else float(tree.linkage_matrix[node_id - n, 2])
            if h >= float(node_h):
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} is not below parent "
                    f"cluster height={float(node_h):.4g} for cluster {idx + 1}; keep original cluster."
                )
                next_clusters.append(parent)
                continue

            sub_ids = fcluster(tree.linkage_matrix, t=h, criterion="distance")
            sub_local = np.unique(sub_ids[leaf_ids])
            if sub_local.size <= 1:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} did not split cluster {idx + 1}; "
                    "keep original cluster."
                )
                next_clusters.append(parent)
                continue

            parts = _partition_subset_by_cut(
                tree,
                all_cluster_ids=sub_ids,
                subset_leaf_ids=leaf_ids,
                cut_height=h,
                min_clone_size=int(min_clone_size),
            )
            if len(parts) == 0:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} generated only clusters smaller than "
                    f"min_clone_size={int(min_clone_size)} or non-monophyletic clusters; keep original cluster."
                )
                next_clusters.append(parent)
                continue

            next_clusters.extend(parts)
            used_cut_heights.append(h)
            cut_segments.append((h, leaf_ids.copy()))

        clusters = next_clusters
        clusters.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]

    return (
        clusters,
        np.asarray(used_cut_heights, dtype=np.float64),
        cut_segments,
        cut_warnings,
    )


def _partition_rooted_subset_by_cut(
    tree: PhyloTree,
    *,
    subset_leaf_ids: np.ndarray,
    cut_height: float,
    min_clone_size: int,
    children: Mapping[int, List[int]],
    node_to_interval: Mapping[int, Tuple[int, int, int]],
    node_height: Mapping[int, float],
) -> List[Dict[str, object]]:
    subset = np.asarray(subset_leaf_ids, dtype=np.int64).reshape(-1)
    out: List[Dict[str, object]] = []
    if subset.size == 0:
        return out

    keep = np.zeros((int(tree.n_leaves),), dtype=bool)
    keep[subset] = True
    stack = [int(tree.root)]

    while stack:
        node_i = int(stack.pop())
        lo, hi, cnt = node_to_interval[int(node_i)]
        leaf_ids = np.asarray(tree.leaf_order[int(lo) : int(hi) + 1], dtype=np.int64)
        in_mask = keep[leaf_ids]
        n_in = int(np.sum(in_mask))
        if n_in <= 0:
            continue

        full_node_is_inside_subset = n_in == int(cnt)
        if full_node_is_inside_subset and float(node_height.get(node_i, 0.0)) <= float(cut_height):
            if int(cnt) >= int(min_clone_size):
                out.append(
                    {
                        "leaf_ids": leaf_ids,
                        "size": int(cnt),
                        "threshold": float(cut_height),
                        "node_id": int(node_i),
                    }
                )
            continue

        child_list = children.get(node_i, [])
        if not child_list:
            if full_node_is_inside_subset and int(cnt) >= int(min_clone_size):
                out.append(
                    {
                        "leaf_ids": leaf_ids,
                        "size": int(cnt),
                        "threshold": float(cut_height),
                        "node_id": int(node_i),
                    }
                )
            continue
        for child in reversed(child_list):
            stack.append(int(child))

    out.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]
    return out


def _clusters_from_clone_result(clone_res: TreeCloneResult) -> List[Dict[str, object]]:
    clusters: List[Dict[str, object]] = []
    for leaf_ids, size, threshold, node_id in zip(
        clone_res.clone_leaf_indices,
        clone_res.clone_sizes.tolist(),
        clone_res.clone_thresholds.tolist(),
        clone_res.clone_nodes.tolist(),
    ):
        leaves = np.asarray(leaf_ids, dtype=np.int64).reshape(-1)
        if leaves.size == 0:
            continue
        clusters.append(
            {
                "leaf_ids": leaves,
                "size": int(size),
                "threshold": float(threshold),
                "node_id": int(node_id),
            }
        )
    clusters.sort(key=lambda c: _cluster_sort_key(clone_res.tree, c["leaf_ids"]))  # type: ignore[index]
    return clusters


def _clone_result_from_clusters(
    *,
    tree: PhyloTree,
    clusters: Sequence[Dict[str, object]],
    cut_heights: np.ndarray,
    cut_segments: List[Tuple[float, np.ndarray]],
    cut_warnings: List[str],
    base_result: Optional[TreeCloneResult] = None,
) -> TreeCloneResult:
    clusters_sorted = [
        {
            "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64).reshape(-1),
            "size": int(c["size"]),
            "threshold": float(c["threshold"]),
            "node_id": int(c["node_id"]),
        }
        for c in clusters
        if np.asarray(c["leaf_ids"], dtype=np.int64).size > 0
    ]
    clusters_sorted.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]

    labels = np.zeros((int(tree.n_leaves),), dtype=np.int32)
    clone_sizes: List[int] = []
    clone_thresholds: List[float] = []
    clone_nodes: List[int] = []
    clone_leaf_indices: List[np.ndarray] = []
    clone_leaf_names: List[np.ndarray] = []

    for cid, c in enumerate(clusters_sorted, start=1):
        leaf_ids = np.asarray(c["leaf_ids"], dtype=np.int64).reshape(-1)
        labels[leaf_ids] = int(cid)
        clone_sizes.append(int(leaf_ids.size))
        clone_thresholds.append(float(c["threshold"]))
        clone_nodes.append(int(c["node_id"]))
        clone_leaf_indices.append(leaf_ids)
        clone_leaf_names.append(np.asarray(tree.leaf_names, dtype=object)[leaf_ids])

    selected_cut_height: Optional[float] = None
    cut_heights_arr = np.asarray(cut_heights, dtype=np.float64)
    if cut_heights_arr.size > 0:
        selected_cut_height = float(cut_heights_arr[0])

    return TreeCloneResult(
        clone_labels=labels,
        distance_thresholds=cut_heights_arr,
        clone_sizes=np.asarray(clone_sizes, dtype=np.int64),
        clone_thresholds=np.asarray(clone_thresholds, dtype=np.float64),
        clone_nodes=np.asarray(clone_nodes, dtype=np.int64),
        clone_leaf_indices=clone_leaf_indices,
        clone_leaf_names=clone_leaf_names,
        n_monophyletic_candidates=int(len(clusters_sorted)),
        cut_height=selected_cut_height,
        cut_heights=cut_heights_arr,
        cut_segments=cut_segments,
        cut_warnings=cut_warnings,
        tree=tree,
        highlight_variant=None if base_result is None else base_result.highlight_variant,
        highlight_source_variant=None if base_result is None else base_result.highlight_source_variant,
        highlight_stats={} if base_result is None else dict(base_result.highlight_stats),
    )


def _apply_cut_depth_plan_to_clone_result(
    clone_res: TreeCloneResult,
    *,
    cut_depth_plan: str,
    min_clone_size: int,
) -> TreeCloneResult:
    tree = clone_res.tree
    n = int(tree.n_leaves)
    first_cut, stages = _parse_existing_cluster_cut_depth_plan(cut_depth_plan)
    cut_warnings: List[str] = []

    def _warn(msg: str) -> None:
        cut_warnings.append(str(msg))
        warnings.warn(str(msg), RuntimeWarning, stacklevel=2)

    clusters = _clusters_from_clone_result(clone_res)
    used_cut_heights: List[float] = [] if first_cut is None else [float(first_cut)]
    cut_segments: List[Tuple[float, np.ndarray]] = []

    rooted_metadata = None
    if tree.linkage_matrix is None:
        rooted_metadata = _prepare_rooted_tree_metadata(tree)

    for stage_i, assigns in enumerate(stages, start=2):
        if len(clusters) == 0:
            _warn(
                f"cut_depth_plan stage {stage_i}: no clusters left to cut; stage ignored."
            )
            break
        if len(assigns) == 0:
            continue

        snapshot = [
            {
                "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64),
                "size": int(c["size"]),
                "threshold": float(c["threshold"]),
                "node_id": int(c["node_id"]),
            }
            for c in clusters
        ]

        k = len(snapshot)
        display_to_idx, n_display = _cut_plan_display_selector_map(
            tree,
            snapshot,
            min_clone_size=int(min_clone_size),
        )
        resolved_map: Dict[int, float] = {}
        for sel, h in assigns:
            if isinstance(sel, str):
                su = sel.upper()
                if su == "L":
                    idx = 0
                elif su == "R":
                    idx = k - 1
                else:
                    _warn(
                        f"cut_depth_plan stage {stage_i}: unsupported selector {sel!r}; ignored."
                    )
                    continue
            else:
                display_id = int(sel)
                if display_id in display_to_idx:
                    idx = int(display_to_idx[display_id])
                else:
                    cuttable = ",".join(str(i) for i in sorted(display_to_idx))
                    _warn(
                        f"cut_depth_plan stage {stage_i}: displayed clone {display_id} out of range "
                        f"(displayed clone ids: 1..{n_display}; cuttable clone ids: {cuttable}); ignored."
                    )
                    continue
            if idx < 0 or idx >= k:
                _warn(
                    f"cut_depth_plan stage {stage_i}: internal cluster index {idx + 1} out of range "
                    f"(available: 1..{k}); ignored."
                )
                continue
            if idx in resolved_map:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cluster {idx + 1} assigned multiple times; "
                    "last cut value is used."
                )
            resolved_map[int(idx)] = float(h)

        if len(resolved_map) == 0:
            _warn(
                f"cut_depth_plan stage {stage_i}: no valid target clusters after parsing; stage ignored."
            )
            continue

        next_clusters: List[Dict[str, object]] = []
        for idx in range(k):
            parent_cluster = snapshot[idx]
            if idx not in resolved_map:
                next_clusters.append(parent_cluster)
                continue

            h = float(resolved_map[idx])
            leaf_ids = np.asarray(parent_cluster["leaf_ids"], dtype=np.int64)
            node_id = int(parent_cluster["node_id"])

            if tree.linkage_matrix is not None:
                node_h = None
                if node_id >= n:
                    node_h = float(tree.linkage_matrix[node_id - n, 2])
                elif node_id >= 0:
                    node_h = 0.0
                if node_h is not None and h >= float(node_h):
                    _warn(
                        f"cut_depth_plan stage {stage_i}: cut={h:.4g} is not below parent "
                        f"cluster height={float(node_h):.4g} for cluster {idx + 1}; keep original cluster."
                    )
                    next_clusters.append(parent_cluster)
                    continue

                sub_ids = fcluster(tree.linkage_matrix, t=h, criterion="distance")
                sub_local = np.unique(sub_ids[leaf_ids])
                if sub_local.size <= 1:
                    _warn(
                        f"cut_depth_plan stage {stage_i}: cut={h:.4g} did not split cluster {idx + 1}; "
                        "keep original cluster."
                    )
                    next_clusters.append(parent_cluster)
                    continue
                parts = _partition_subset_by_cut(
                    tree,
                    all_cluster_ids=sub_ids,
                    subset_leaf_ids=leaf_ids,
                    cut_height=h,
                    min_clone_size=int(min_clone_size),
                )
            else:
                assert rooted_metadata is not None
                _, children, _, node_to_interval, node_height = rooted_metadata
                if node_id >= 0:
                    node_h = float(node_height.get(node_id, 0.0))
                    if h >= node_h:
                        _warn(
                            f"cut_depth_plan stage {stage_i}: cut={h:.4g} is not below parent "
                            f"cluster height={float(node_h):.4g} for cluster {idx + 1}; keep original cluster."
                        )
                        next_clusters.append(parent_cluster)
                        continue
                    parts = _partition_rooted_node_by_cut(
                        tree,
                        subtree_node_id=node_id,
                        cut_height=h,
                        min_clone_size=int(min_clone_size),
                        children=children,
                        node_to_interval=node_to_interval,
                        node_height=node_height,
                    )
                else:
                    parts = _partition_rooted_subset_by_cut(
                        tree,
                        subset_leaf_ids=leaf_ids,
                        cut_height=h,
                        min_clone_size=int(min_clone_size),
                        children=children,
                        node_to_interval=node_to_interval,
                        node_height=node_height,
                    )

            if len(parts) == 0:
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} generated only clusters smaller than "
                    f"min_clone_size={int(min_clone_size)} or non-monophyletic clusters; keep original cluster."
                )
                next_clusters.append(parent_cluster)
                continue
            if len(parts) == 1 and np.array_equal(
                np.asarray(parts[0]["leaf_ids"], dtype=np.int64),
                leaf_ids,
            ):
                _warn(
                    f"cut_depth_plan stage {stage_i}: cut={h:.4g} did not split cluster {idx + 1}; "
                    "keep original cluster."
                )
                next_clusters.append(parent_cluster)
                continue

            next_clusters.extend(parts)
            used_cut_heights.append(h)
            cut_segments.append((h, leaf_ids.copy()))

        clusters = next_clusters
        clusters.sort(key=lambda c: _cluster_sort_key(tree, c["leaf_ids"]))  # type: ignore[index]

    return _clone_result_from_clusters(
        tree=tree,
        clusters=clusters,
        cut_heights=np.asarray(used_cut_heights, dtype=np.float64),
        cut_segments=cut_segments,
        cut_warnings=cut_warnings,
        base_result=clone_res,
    )


def _collect_monophyletic_candidates_edgecut(
    tree: PhyloTree,
    *,
    thresholds: np.ndarray,
    min_clone_size: int,
) -> Dict[Tuple[int, ...], Dict[str, object]]:
    """Sweep cut thresholds on rooted tree heights for non-linkage trees."""
    n = int(tree.n_leaves)
    if n <= 1:
        return {}

    parent, _, postorder, node_to_interval, node_height = _prepare_rooted_tree_metadata(tree)

    thresholds = np.asarray(thresholds, dtype=np.float64)
    thresholds = np.unique(thresholds[np.isfinite(thresholds)])
    thresholds.sort()
    if thresholds.size == 0:
        return {}

    candidate_by_leaves: Dict[Tuple[int, ...], Dict[str, object]] = {}

    for t in thresholds.tolist():
        tt = float(t)
        for node in postorder:
            node_i = int(node)
            node_h = float(node_height.get(node_i, 0.0))
            if node_h > tt:
                continue
            lo, hi, cnt = node_to_interval[node_i]
            if cnt < int(min_clone_size) or cnt >= n:
                continue
            parent_i = int(parent.get(node_i, -1))
            parent_h = np.inf if parent_i < 0 else float(node_height.get(parent_i, np.inf))
            if not (node_h <= tt < parent_h):
                continue

            leaf_ids = tree.leaf_order[int(lo) : int(hi) + 1]
            key = tuple(int(x) for x in leaf_ids.tolist())
            prev = candidate_by_leaves.get(key)
            if prev is None or tt < float(prev["threshold"]):
                candidate_by_leaves[key] = {
                    "leaf_ids": np.asarray(key, dtype=np.int64),
                    "size": int(cnt),
                    "threshold": tt,
                    "node_id": int(node_i),
                }

    return candidate_by_leaves


def _collect_monophyletic_candidates_linkage(
    tree: PhyloTree,
    *,
    thresholds: np.ndarray,
    min_clone_size: int,
) -> Dict[Tuple[int, ...], Dict[str, object]]:
    """Sweep cut thresholds on linkage merge heights (dendrogram distance)."""
    if tree.linkage_matrix is None:
        raise ValueError("linkage matrix is required for linkage cut collection.")

    n = int(tree.n_leaves)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    thresholds = np.unique(thresholds[np.isfinite(thresholds)])
    thresholds.sort()
    if thresholds.size == 0:
        return {}

    candidate_by_leaves: Dict[Tuple[int, ...], Dict[str, object]] = {}

    for t in thresholds.tolist():
        tt = float(t)
        clu = fcluster(tree.linkage_matrix, t=tt, criterion="distance")
        for cid in np.unique(clu).tolist():
            leaf_ids = np.flatnonzero(clu == int(cid)).astype(np.int64)
            cnt = int(leaf_ids.size)
            if cnt < int(min_clone_size) or cnt >= n:
                continue

            ranks = np.sort(tree.leaf_rank[leaf_ids])
            lo = int(ranks[0])
            hi = int(ranks[-1])
            node_id = -1
            # For linkage flat clusters, contiguity usually holds and maps to one node.
            # If exact mapping is unavailable (e.g., tie handling at cut), keep the cluster.
            if hi - lo + 1 == cnt:
                mapped = tree.interval_to_node.get((lo, hi, cnt))
                if mapped is not None:
                    node_id = int(mapped)

            key = tuple(sorted(int(x) for x in leaf_ids.tolist()))
            prev = candidate_by_leaves.get(key)
            if prev is None or tt < float(prev["threshold"]):
                candidate_by_leaves[key] = {
                    "leaf_ids": np.asarray(key, dtype=np.int64),
                    "size": cnt,
                    "threshold": tt,
                    "node_id": int(node_id),
                }

    return candidate_by_leaves


def cluster_tree_monophyletic(
    embedding: Optional[np.ndarray],
    *,
    tree: Optional[PhyloTree] = None,
    spot_names: Optional[Sequence[str]] = None,
    top_n: int = 10,
    min_clone_size: int = 20,
    min_cluster_pixels: Optional[int] = None,
    distance_thresholds: Optional[Sequence[float]] = None,
    n_thresholds: int = 25,
    metric: str = "euclidean",
    disjoint: bool = True,
    tree_method: str = "linkage_average",
    linkage_method: str = "average",
    cut_height: Optional[float] = None,
    cut_depth_plan: Optional[str] = None,
) -> TreeCloneResult:
    """Cluster spots on a tree cut + monophyly filtering.

    Workflow:
      1) build a tree from embedding distances, or reuse a provided tree.
         - `tree_method='linkage_average'` uses scipy linkage (fast; default).
      2) cut the tree at branch-length threshold(s).
         - set `cut_height` for a single explicit distance cut.
         - or set `cut_depth_plan` for staged cuts, e.g. `75:1-21,2-30:1-10`.
         - otherwise run a threshold sweep.
         - for linkage trees, this distance is the dendrogram y-axis height.
         - for rooted Newick trees, this distance is the rendered node height above leaves.
      3) keep only components that are monophyletic clades.
      4) report top-n largest clades as clone labels (others -> 0).
    """
    if min_cluster_pixels is not None:
        min_clone_size = int(min_cluster_pixels)

    if top_n <= 0:
        raise ValueError("top_n must be > 0.")
    if min_clone_size < 2:
        raise ValueError("min_clone_size must be >= 2.")

    if tree is None:
        if embedding is None:
            raise ValueError("embedding is required when tree is not provided.")
        Z = np.asarray(embedding, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("embedding must be a 2D array (n_spots, emb_dim).")
        n_spots = int(Z.shape[0])
        if n_spots < 2:
            raise ValueError("Need at least two spots.")
        if spot_names is not None and len(spot_names) != n_spots:
            raise ValueError("spot_names length must equal number of embedding rows.")

        method = str(tree_method).strip().lower()
        if method in {"linkage", "linkage_average", "average_linkage"}:
            tree_use = _linkage_tree_from_embedding(
                Z,
                leaf_names=spot_names,
                metric=metric,
                linkage_method=linkage_method,
            )
        else:
            raise ValueError(
                f"Unknown tree_method={tree_method!r}. "
                "Use 'linkage_average'."
            )
    else:
        tree_use = tree
        n_spots = int(tree_use.n_leaves)
        if n_spots < 2:
            raise ValueError("Need at least two spots.")
        if spot_names is not None:
            if len(spot_names) != n_spots:
                raise ValueError("spot_names length must equal tree leaf count.")
            if [str(v) for v in list(spot_names)] != [str(v) for v in tree_use.leaf_names.tolist()]:
                raise ValueError("spot_names must match tree.leaf_names order.")

    used_cut_heights = np.asarray([], dtype=np.float64)
    cut_segments: List[Tuple[float, np.ndarray]] = []
    cut_warnings: List[str] = []

    if cut_depth_plan is not None:
        if cut_height is not None:
            raise ValueError("Use either cut_height or cut_depth_plan, not both.")
        if distance_thresholds is not None:
            raise ValueError("distance_thresholds cannot be combined with cut_depth_plan.")

        clusters, used_cut_heights, cut_segments, cut_warnings = _apply_cut_depth_plan(
            tree_use,
            cut_depth_plan=str(cut_depth_plan),
            min_clone_size=int(min_clone_size),
        )
        candidate_by_leaves: Dict[Tuple[int, ...], Dict[str, object]] = {}
        for c in clusters:
            key = tuple(int(x) for x in np.asarray(c["leaf_ids"], dtype=np.int64).tolist())
            candidate_by_leaves[key] = {
                "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64),
                "size": int(c["size"]),
                "threshold": float(c["threshold"]),
                "node_id": int(c["node_id"]),
            }
        thresholds = used_cut_heights
        selected_cut_height = float(used_cut_heights[0]) if used_cut_heights.size > 0 else None
    else:
        if tree_use.linkage_matrix is not None:
            cut_source = np.asarray(tree_use.linkage_matrix[:, 2], dtype=np.float64)
        else:
            cut_source = _rooted_tree_cut_heights(tree_use)

        thresholds, selected_cut_height = _resolve_cut_thresholds(
            branch_lengths=cut_source,
            distance_thresholds=distance_thresholds,
            n_thresholds=n_thresholds,
            cut_height=cut_height,
        )

        if tree_use.linkage_matrix is not None:
            candidate_by_leaves = _collect_monophyletic_candidates_linkage(
                tree_use,
                thresholds=thresholds,
                min_clone_size=int(min_clone_size),
            )
        else:
            candidate_by_leaves = _collect_monophyletic_candidates_edgecut(
                tree_use,
                thresholds=thresholds,
                min_clone_size=int(min_clone_size),
            )
        if cut_height is not None:
            for c in _collect_uncovered_monophyletic_candidates(
                tree_use,
                list(candidate_by_leaves.values()),
                min_clone_size=int(min_clone_size),
            ):
                key = tuple(int(x) for x in np.asarray(c["leaf_ids"], dtype=np.int64).tolist())
                candidate_by_leaves.setdefault(
                    key,
                    {
                        "leaf_ids": np.asarray(c["leaf_ids"], dtype=np.int64),
                        "size": int(c["size"]),
                        "threshold": float(c["threshold"]),
                        "node_id": int(c["node_id"]),
                    },
                )

    candidates = list(candidate_by_leaves.values())
    if cut_depth_plan is None:
        candidates.sort(key=lambda x: (-int(x["size"]), float(x["threshold"])))
    else:
        candidates.sort(key=lambda x: _cluster_sort_key(tree_use, x["leaf_ids"]))  # type: ignore[index]

    selected: List[Dict[str, object]] = []
    used = set()
    for c in candidates:
        leaf_ids = [int(v) for v in c["leaf_ids"].tolist()]  # type: ignore[index]
        if disjoint and any(v in used for v in leaf_ids):
            continue
        selected.append(c)
        used.update(leaf_ids)
        if cut_depth_plan is None and len(selected) >= int(top_n):
            break

    selected.sort(
        key=lambda c: _cluster_sort_key(
            tree_use,
            np.asarray(c["leaf_ids"], dtype=np.int64),
        )
    )

    labels = np.zeros((n_spots,), dtype=np.int32)
    clone_sizes = []
    clone_thresholds = []
    clone_nodes = []
    clone_leaf_indices: List[np.ndarray] = []
    clone_leaf_names: List[np.ndarray] = []

    for i, c in enumerate(selected, start=1):
        leaf_ids = np.asarray(c["leaf_ids"], dtype=np.int64)
        labels[leaf_ids] = int(i)
        clone_sizes.append(int(c["size"]))
        clone_thresholds.append(float(c["threshold"]))
        clone_nodes.append(int(c["node_id"]))
        clone_leaf_indices.append(leaf_ids)
        clone_leaf_names.append(tree_use.leaf_names[leaf_ids])

    if selected_cut_height is None:
        if thresholds.size == 1:
            selected_cut_height = float(thresholds[0])
        elif len(clone_thresholds) > 0:
            selected_cut_height = float(clone_thresholds[0])

    if cut_depth_plan is None:
        if cut_height is not None:
            cut_segments = [(float(cut_height), np.arange(n_spots, dtype=np.int64))]
        elif thresholds.size == 1:
            cut_segments = [
                (float(thresholds[0]), np.arange(n_spots, dtype=np.int64))
            ]

    return TreeCloneResult(
        clone_labels=labels,
        distance_thresholds=thresholds,
        clone_sizes=np.asarray(clone_sizes, dtype=np.int64),
        clone_thresholds=np.asarray(clone_thresholds, dtype=np.float64),
        clone_nodes=np.asarray(clone_nodes, dtype=np.int64),
        clone_leaf_indices=clone_leaf_indices,
        clone_leaf_names=clone_leaf_names,
        n_monophyletic_candidates=len(candidates),
        cut_height=selected_cut_height,
        cut_heights=np.asarray(thresholds, dtype=np.float64),
        cut_segments=cut_segments,
        cut_warnings=cut_warnings,
        tree=tree_use,
    )


def plot_spatial_clones(
    x: Sequence[float],
    y: Sequence[float],
    clone_labels: Sequence[int],
    *,
    select_clone: Optional[Union[str, int, Sequence[int]]] = None,
    image: Optional[np.ndarray] = None,
    title: str = "Monophyletic Clones",
    point_size: float = 8.0,
    alpha: float = 0.90,
    invert_y_axis: bool = True,
    cluster_color_map: Optional[Mapping[int, Tuple[float, float, float]]] = None,
    legend_loc: Optional[str] = "outside_right",
    axis_reference_x: Optional[Sequence[float]] = None,
    axis_reference_y: Optional[Sequence[float]] = None,
    out_path: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot clone labels on spatial coordinates (optionally overlay image).

    ``axis_reference_x`` and ``axis_reference_y`` can retain the coordinate
    range of a larger, unfiltered spot set without drawing those spots.
    """
    plt = _import_pyplot()
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    lab, _ = _apply_select_clone_labels(clone_labels, select_clone)
    if not (x_arr.size == y_arr.size == lab.size):
        raise ValueError("x, y, clone_labels must have the same length.")

    fig, ax = plt.subplots(figsize=(8, 8))
    if image is not None:
        image_arr = np.asarray(image)
        if image_arr.dtype.kind == "f" and image_arr.size > 0 and float(np.nanmax(image_arr)) > 1.0:
            image_arr = np.clip(image_arr, 0.0, 255.0).astype(np.uint8)
        ax.imshow(image_arr, alpha=1.0)

    uniq = np.unique(lab)
    color_map = build_clone_color_map(lab)
    if cluster_color_map is not None:
        for k, v in cluster_color_map.items():
            color_map[int(k)] = (float(v[0]), float(v[1]), float(v[2]))

    for cid in uniq.tolist():
        mask = lab == int(cid)
        if int(cid) == 0:
            color = "#B0B0B0"
            name = "unassigned"
        else:
            color = color_map[int(cid)]
            name = f"clone_{int(cid)}"
        ax.scatter(
            x_arr[mask],
            y_arr[mask],
            s=float(point_size),
            c=[color],
            alpha=float(alpha),
            linewidths=0.0,
            label=name,
        )

    if axis_reference_x is not None or axis_reference_y is not None:
        if axis_reference_x is None or axis_reference_y is None:
            raise ValueError("axis_reference_x and axis_reference_y must be provided together.")
        ref_x = np.asarray(axis_reference_x, dtype=np.float64).reshape(-1)
        ref_y = np.asarray(axis_reference_y, dtype=np.float64).reshape(-1)
        if ref_x.size != ref_y.size:
            raise ValueError("axis_reference_x and axis_reference_y must have the same length.")
        finite_ref = np.isfinite(ref_x) & np.isfinite(ref_y)
        if np.any(finite_ref):
            ax.update_datalim(np.column_stack((ref_x[finite_ref], ref_y[finite_ref])))
            ax.autoscale_view()

    if invert_y_axis:
        ax.invert_yaxis()
    ax.set_title(title)
    if image is None:
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x_pixel")
        ax.set_ylabel("y_pixel")
    else:
        ax.axis("off")

    if uniq.size <= 20 and legend_loc is not None and str(legend_loc).strip() != "":
        legend_loc_str = str(legend_loc).strip().lower()
        if legend_loc_str == "outside_right":
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                borderaxespad=0.0,
                frameon=False,
                fontsize=8,
                markerscale=1.6,
            )
        else:
            ax.legend(loc=str(legend_loc), frameon=False, fontsize=8, markerscale=1.6)

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=220, bbox_inches="tight")

    plt.show()
    return fig, ax


def run_tree_clone_clustering(
    *,
    embedding: Optional[np.ndarray],
    spot_names: Sequence[str],
    x: Sequence[float],
    y: Sequence[float],
    tree: Optional[PhyloTree] = None,
    image: Optional[np.ndarray] = None,
    sample_id: str = "sample",
    top_n: int = 10,
    min_clone_size: int = 20,
    min_cluster_pixels: Optional[int] = None,
    distance_thresholds: Optional[Sequence[float]] = None,
    n_thresholds: int = 25,
    metric: str = "euclidean",
    disjoint: bool = True,
    tree_method: str = "linkage_average",
    linkage_method: str = "average",
    cut_height: Optional[float] = None,
    cut_depth_plan: Optional[str] = None,
    highlight: Optional[str] = None,
    select_clone: Optional[Union[str, int, Sequence[int]]] = None,
    variant_matrix_path: Optional[
        Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]]
    ] = None,
    point_size: float = 10.0,
    alpha: float = 0.90,
) -> TreeCloneRunResult:
    """Compute tree-based clones in memory for notebook rendering.

    Use `cut_height` for one global distance cut, or `cut_depth_plan` for staged
    per-cluster cuts, e.g. `75:1-21,2-30:1-10`.
    """
    if min_cluster_pixels is not None:
        min_clone_size = int(min_cluster_pixels)

    select_clone_spec = _canonicalize_select_clone_spec(select_clone)
    highlight_spec = None if highlight is None else str(highlight).strip()
    if highlight_spec == "":
        highlight_spec = None
    if highlight_spec is not None and (
        cut_height is not None or distance_thresholds is not None
    ):
        raise ValueError("highlight cannot be combined with cut_height or distance_thresholds.")

    variant_matrix_paths = _coerce_variant_matrix_paths(variant_matrix_path)

    spot_names_arr = np.asarray(list(spot_names), dtype=object)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if tree is None:
        if embedding is None:
            raise ValueError("embedding is required when tree is not provided.")
        embedding_arr = np.asarray(embedding, dtype=np.float64)
        if highlight_spec is not None:
            if embedding_arr.ndim != 2:
                raise ValueError("embedding must be a 2D array (n_spots, emb_dim).")
            if int(embedding_arr.shape[0]) != int(len(spot_names_arr)):
                raise ValueError("spot_names length must equal number of embedding rows.")
            method = str(tree_method).strip().lower()
            if method in {"linkage", "linkage_average", "average_linkage"}:
                tree_use = _linkage_tree_from_embedding(
                    embedding_arr,
                    leaf_names=spot_names,
                    metric=metric,
                    linkage_method=linkage_method,
                )
            else:
                raise ValueError(
                    f"Unknown tree_method={tree_method!r}. "
                    "Use 'linkage_average'."
                )
            clone_res = cluster_tree_highlight_variant(
                tree=tree_use,
                spot_names=spot_names,
                highlight=highlight_spec,
                variant_matrix_path=variant_matrix_paths,
                min_clone_size=min_clone_size,
            )
            if cut_depth_plan is not None:
                clone_res = _apply_cut_depth_plan_to_clone_result(
                    clone_res,
                    cut_depth_plan=str(cut_depth_plan),
                    min_clone_size=int(min_clone_size),
                )
        else:
            clone_res = cluster_tree_monophyletic(
                embedding=embedding,
                tree=None,
                spot_names=spot_names,
                top_n=top_n,
                min_clone_size=min_clone_size,
                min_cluster_pixels=min_cluster_pixels,
                distance_thresholds=distance_thresholds,
                n_thresholds=n_thresholds,
                metric=metric,
                disjoint=disjoint,
                tree_method=tree_method,
                linkage_method=linkage_method,
                cut_height=cut_height,
                cut_depth_plan=cut_depth_plan,
            )
    else:
        if int(tree.n_leaves) != int(len(spot_names_arr)):
            raise ValueError("spot_names length must match tree leaf count when tree is provided.")
        tree_spot_names = [str(v) for v in np.asarray(tree.leaf_names, dtype=object).tolist()]
        provided_spot_names = [str(v) for v in spot_names_arr.tolist()]
        if tree_spot_names != provided_spot_names:
            raise ValueError("spot_names must match tree.leaf_names order when tree is provided.")
        if x_arr.size != int(tree.n_leaves) or y_arr.size != int(tree.n_leaves):
            raise ValueError("x and y must match tree leaf count when tree is provided.")
        if highlight_spec is not None:
            clone_res = cluster_tree_highlight_variant(
                tree=tree,
                spot_names=spot_names,
                highlight=highlight_spec,
                variant_matrix_path=variant_matrix_paths,
                min_clone_size=min_clone_size,
            )
            if cut_depth_plan is not None:
                clone_res = _apply_cut_depth_plan_to_clone_result(
                    clone_res,
                    cut_depth_plan=str(cut_depth_plan),
                    min_clone_size=int(min_clone_size),
                )
        else:
            clone_res = cluster_tree_monophyletic(
                embedding=None,
                tree=tree,
                spot_names=spot_names,
                top_n=top_n,
                min_clone_size=min_clone_size,
                min_cluster_pixels=min_cluster_pixels,
                distance_thresholds=distance_thresholds,
                n_thresholds=n_thresholds,
                disjoint=disjoint,
                cut_height=cut_height,
                cut_depth_plan=cut_depth_plan,
            )
        if embedding is None:
            embedding_arr = np.empty((int(tree.n_leaves), 0), dtype=np.float64)
        else:
            embedding_arr = np.asarray(embedding, dtype=np.float64)

    display_labels, _ = _apply_select_clone_labels(
        clone_res.clone_labels,
        select_clone_spec,
    )
    cluster_color_map = build_clone_color_map(display_labels)

    return TreeCloneRunResult(
        clone_result=clone_res,
        cut_height=clone_res.cut_height,
        cut_heights=np.asarray(clone_res.cut_heights, dtype=np.float64),
        cluster_color_map=cluster_color_map,
        cut_warnings=list(clone_res.cut_warnings),
        display_clone_labels=np.asarray(display_labels, dtype=np.int64),
        _embedding=embedding_arr,
        _tree=clone_res.tree,
        _spot_names=spot_names_arr,
        _x=x_arr,
        _y=y_arr,
        _image=None if image is None else np.asarray(image),
        _sample_id=str(sample_id),
        _top_n=int(top_n),
        _min_clone_size=int(min_clone_size),
        _distance_thresholds=(
            None
            if distance_thresholds is None
            else np.asarray(list(distance_thresholds), dtype=np.float64)
        ),
        _n_thresholds=int(n_thresholds),
        _metric=str(metric),
        _disjoint=bool(disjoint),
        _tree_method=str(clone_res.tree.tree_method),
        _linkage_method=str(linkage_method),
        _point_size=float(point_size),
        _alpha=float(alpha),
        _cut_depth_plan=cut_depth_plan,
        _select_clone=select_clone_spec,
        _highlight=highlight_spec,
        _variant_matrix_paths=tuple(variant_matrix_paths),
    )
