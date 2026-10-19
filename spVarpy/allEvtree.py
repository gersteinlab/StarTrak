from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import betaln
from .utils import norm_pixel_name
from .tree_clone import PhyloTree, _add_edge, _parse_select_clone_groups, _finalize_rooted_tree, build_clone_color_map, plot_spatial_clones


CELL_RE = re.compile(r"\d+/\d+")
MT_CHROMS = {"M", "MT", "CHRM", "CHRMT"}


@dataclass
class TreeTraversal:
    parent: Dict[int, int]
    children: Dict[int, List[int]]
    postorder: List[int]
    node_to_interval: Dict[int, Tuple[int, int, int]]


@dataclass
class _ParsedNewickNode:
    name: Optional[str] = None
    length: Optional[float] = None
    children: List["_ParsedNewickNode"] = field(default_factory=list)
    node_id: int = -1


class _NewickTreeParser:
    def __init__(self, text: str) -> None:
        self.text = str(text).strip()
        self.n = len(self.text)
        self.i = 0

    def parse(self) -> _ParsedNewickNode:
        node = self._parse_subtree()
        self._skip_ws()
        if self.i < self.n and self.text[self.i] == ";":
            self.i += 1
        self._skip_ws()
        if self.i != self.n:
            raise ValueError(
                f"Unexpected trailing content in Newick near index {self.i}: {self.text[self.i:self.i+32]!r}"
            )
        return node

    def _skip_ws(self) -> None:
        while self.i < self.n and self.text[self.i].isspace():
            self.i += 1

    def _peek(self) -> Optional[str]:
        self._skip_ws()
        if self.i >= self.n:
            return None
        return self.text[self.i]

    def _consume(self, token: str) -> None:
        self._skip_ws()
        if self.i >= self.n or self.text[self.i] != token:
            raise ValueError(f"Expected {token!r} at index {self.i}")
        self.i += 1

    def _parse_subtree(self) -> _ParsedNewickNode:
        self._skip_ws()
        if self._peek() == "(":
            self._consume("(")
            children: List[_ParsedNewickNode] = []
            while True:
                children.append(self._parse_subtree())
                self._skip_ws()
                ch = self._peek()
                if ch == ",":
                    self._consume(",")
                    continue
                if ch == ")":
                    self._consume(")")
                    break
                raise ValueError(f"Expected ',' or ')' at index {self.i}")
            return _ParsedNewickNode(
                name=self._parse_label(),
                length=self._parse_length(),
                children=children,
            )
        name = self._parse_label()
        if name is None or name == "":
            raise ValueError(f"Leaf without label near index {self.i}")
        return _ParsedNewickNode(name=name, length=self._parse_length(), children=[])

    def _parse_label(self) -> Optional[str]:
        self._skip_ws()
        if self.i >= self.n:
            return None
        ch = self.text[self.i]
        if ch in ",():;":
            return None
        if ch == "'":
            self.i += 1
            buf: List[str] = []
            while self.i < self.n:
                cur = self.text[self.i]
                if cur == "'":
                    if self.i + 1 < self.n and self.text[self.i + 1] == "'":
                        buf.append("'")
                        self.i += 2
                        continue
                    self.i += 1
                    break
                buf.append(cur)
                self.i += 1
            return "".join(buf)
        start = self.i
        while self.i < self.n and self.text[self.i] not in ",():;":
            self.i += 1
        return self.text[start:self.i].strip()

    def _parse_length(self) -> Optional[float]:
        self._skip_ws()
        if self.i >= self.n or self.text[self.i] != ":":
            return None
        self.i += 1
        self._skip_ws()
        start = self.i
        while self.i < self.n and self.text[self.i] not in ",();":
            self.i += 1
        token = self.text[start:self.i].strip()
        if token == "":
            return None
        return float(token)


def _newick_text_to_tree(newick_text: str) -> PhyloTree:
    root_node = _NewickTreeParser(newick_text).parse()
    leaf_names: List[str] = []

    def _assign_leaf_ids(node: _ParsedNewickNode) -> None:
        if not node.children:
            node.node_id = int(len(leaf_names))
            leaf_names.append(str(node.name))
            return
        for child in node.children:
            _assign_leaf_ids(child)
    _assign_leaf_ids(root_node)
    n_leaves = int(len(leaf_names))
    if n_leaves < 2:
        raise ValueError("Newick tree must contain at least two leaves.")
    next_internal = int(n_leaves)

    def _assign_internal_ids(node: _ParsedNewickNode) -> None:
        nonlocal next_internal
        if not node.children:
            return
        for child in node.children:
            _assign_internal_ids(child)
        node.node_id = int(next_internal)
        next_internal += 1
    _assign_internal_ids(root_node)

    adjacency: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(next_internal)}

    def _connect(parent: _ParsedNewickNode) -> None:
        for child in parent.children:
            edge_len = 0.0 if child.length is None else max(0.0, float(child.length))
            _add_edge(adjacency, int(parent.node_id), int(child.node_id), edge_len)
            _connect(child)
    _connect(root_node)
    return _finalize_rooted_tree(
        n_leaves=n_leaves,
        leaf_names=np.asarray(leaf_names, dtype=object),
        adjacency=adjacency,
        root=int(root_node.node_id),
        tree_method="newick",
        linkage_matrix=None,
    )


def _parse_mn_from_slice(s: str, a: int, b: int) -> Tuple[int, int]:
    if b - a <= 0:
        return (0, 0)
    alt = 0
    depth = 0
    i = a
    while i < b and s[i] != "/":
        ch = s[i]
        if "0" <= ch <= "9":
            alt = alt * 10 + (ord(ch) - 48)
        else:
            return (0, 0)
        i += 1
    if i >= b or s[i] != "/":
        return (0, 0)
    i += 1
    while i < b:
        ch = s[i]
        if "0" <= ch <= "9":
            depth = depth * 10 + (ord(ch) - 48)
        else:
            break
        i += 1
    if alt < 0:
        alt = 0
    if depth < 0:
        depth = 0
    if alt > depth:
        alt = depth
    return (alt, depth)


def is_mt_variant(variant_id: str) -> bool:
    chrom = str(variant_id).strip().split(":", 1)[0].strip().upper()
    preferred = str(os.environ.get("SPVAR_MT_CHROM_TOKEN", "")).strip().upper()
    if preferred in MT_CHROMS:
        return chrom == preferred
    return chrom in MT_CHROMS


def _prepare_tree_traversal(tree: PhyloTree) -> TreeTraversal:
    root = int(tree.root)
    parent: Dict[int, int] = {root: -1}
    children: Dict[int, List[int]] = {}
    stack = [root]
    order: List[int] = []
    while stack:
        node = stack.pop()
        order.append(node)
        child_list: List[int] = []
        for nxt, _ in tree.adjacency.get(node, []):
            nxt_i = int(nxt)
            if nxt_i == parent[node]:
                continue
            parent[nxt_i] = node
            child_list.append(nxt_i)
            stack.append(nxt_i)
        children[node] = child_list
    postorder = order[::-1]
    node_to_interval: Dict[int, Tuple[int, int, int]] = {}
    for node in postorder:
        node_i = int(node)
        child_list = children.get(node_i, [])
        if not child_list:
            rank = int(tree.leaf_rank[node_i])
            node_to_interval[node_i] = (rank, rank, 1)
            continue
        child_intervals = [node_to_interval[int(child)] for child in child_list]
        node_to_interval[node_i] = (
            int(min(interval[0] for interval in child_intervals)),
            int(max(interval[1] for interval in child_intervals)),
            int(sum(interval[2] for interval in child_intervals)),
        )
    for node, child_list in children.items():
        child_list.sort(key=lambda child: node_to_interval.get(int(child), (10**12, 10**12, 10**12))[0])
    return TreeTraversal(
        parent=parent,
        children=children,
        postorder=postorder,
        node_to_interval=node_to_interval,
    )


def _log_beta_binom_marginal(alt_sum: float, ref_sum: float, *, alpha: float, beta: float) -> float:
    return float(betaln(alt_sum + alpha, ref_sum + beta) - betaln(alpha, beta))


def _pick_spatial_coord_columns(columns: Sequence[object]) -> List[str]:
    colset = {str(x) for x in columns}
    if {"imageX", "imageY"}.issubset(colset):
        return ["imageX", "imageY"]
    if {"x_pixel", "y_pixel"}.issubset(colset):
        return ["x_pixel", "y_pixel"]
    if {"X", "Y"}.issubset(colset):
        return ["X", "Y"]
    return []


def _compute_rooted_tree_layout(
    tree: PhyloTree,
    traversal: TreeTraversal,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    root = int(tree.root)
    edge_to_parent: Dict[int, float] = {root: 0.0}
    for node, parent in traversal.parent.items():
        parent_i = int(parent)
        node_i = int(node)
        if parent_i < 0:
            continue
        edge_len = 0.0
        for nxt, length in tree.adjacency.get(parent_i, []):
            if int(nxt) == node_i:
                edge_len = float(length)
                break
        edge_to_parent[node_i] = float(edge_len)
    height_from_leaf: Dict[int, float] = {}
    for node in traversal.postorder:
        node_i = int(node)
        children = [int(child) for child in traversal.children.get(node_i, [])]
        if not children:
            height_from_leaf[node_i] = 0.0
            continue
        height_from_leaf[node_i] = max(
            float(edge_to_parent.get(child, 0.0)) + float(height_from_leaf[child])
            for child in children
        )
    x_pos: Dict[int, float] = {
        int(leaf): float(rank)
        for rank, leaf in enumerate(tree.leaf_order.astype(np.int64).tolist())
    }
    for node in traversal.postorder:
        node_i = int(node)
        children = [int(child) for child in traversal.children.get(node_i, [])]
        if children:
            x_pos[node_i] = float(np.mean([x_pos[int(child)] for child in children]))
    return x_pos, height_from_leaf


def load_spatial_layout(
    spot_meta_path: Path | str,
    tree_spots: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, str]]:
    spot_df = pd.read_csv(spot_meta_path, sep="\t", low_memory=False)
    key_col = "spot" if "spot" in spot_df.columns else ("pixel" if "pixel" in spot_df.columns else None)
    coord_cols = _pick_spatial_coord_columns(spot_df.columns)
    if len(coord_cols) < 2:
        raise ValueError("spot_meta must contain XY coordinates.")
    need = [norm_pixel_name(x) for x in tree_spots]
    key_sets: List[Tuple[str, List[str]]] = []
    if key_col is not None:
        key_sets.append((key_col, spot_df[key_col].astype(str).map(norm_pixel_name).tolist()))
    if {"X", "Y"}.issubset(spot_df.columns):
        x_tokens = (
            pd.to_numeric(spot_df["X"], errors="raise")
            .map(lambda v: str(int(v)) if float(v).is_integer() else str(v))
            .tolist()
        )
        y_tokens = (
            pd.to_numeric(spot_df["Y"], errors="raise")
            .map(lambda v: str(int(v)) if float(v).is_integer() else str(v))
            .tolist()
        )
        key_sets.append(("X_Y", [f"{x}_{y}" for x, y in zip(x_tokens, y_tokens)]))
        key_sets.append(("Y_X", [f"{y}_{x}" for x, y in zip(x_tokens, y_tokens)]))
    if not key_sets:
        raise ValueError("spot_meta must contain a spot/pixel column or X/Y coordinates.")
    best_df: Optional[pd.DataFrame] = None
    best_missing = list(tree_spots)
    best_key_name = ""
    for key_name, keys in key_sets:
        lookup = spot_df.copy()
        lookup["__spot_norm"] = keys
        lookup = lookup.drop_duplicates("__spot_norm", keep="first").set_index("__spot_norm")
        missing = [tree_spots[i] for i, spot in enumerate(need) if spot not in lookup.index]
        if len(missing) < len(best_missing):
            best_df = lookup
            best_missing = missing
            best_key_name = key_name
        if not missing:
            break
    if best_df is None or best_missing:
        raise ValueError(
            f"spot_meta could not match all tree spots; best key={best_key_name}, "
            f"missing={len(best_missing)}. Examples: {best_missing[:5]}"
        )
    print("spot_meta key used:", best_key_name)
    x = pd.to_numeric(best_df.loc[need, coord_cols[0]], errors="raise").to_numpy(dtype=float)
    y = pd.to_numeric(best_df.loc[need, coord_cols[1]], errors="raise").to_numpy(dtype=float)
    return x, y, (str(coord_cols[0]), str(coord_cols[1]))


def render_tree_png(
    spatialtree,
    *,
    run_sample_id: str,
    point_size: Optional[float] = None,
    alpha: Optional[float] = None,
    clone_color: Optional[Union[str, Sequence[str]]] = None,
    clone_legend_loc: str = "outside_right",
    removeunassigned: bool = False,
    fillinstrips: bool = False,
):
    """Display the spatial clone plots and tree directly in the notebook."""
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors

    tree = spatialtree.clone_result.tree
    traversal = _prepare_tree_traversal(tree)
    x_pos, heights = _compute_rooted_tree_layout(tree, traversal)
    display_labels = getattr(spatialtree, "display_clone_labels", None)
    if display_labels is None:
        labels = np.asarray(spatialtree.clone_result.clone_labels, dtype=np.int64)
    else:
        labels = np.asarray(display_labels, dtype=np.int64)
    palette = build_clone_color_map(labels)
    point_size_use = float(getattr(spatialtree, "_point_size", 10.0) if point_size is None else point_size)
    alpha_use = float(getattr(spatialtree, "_alpha", 0.90) if alpha is None else alpha)
    spatialtree._point_size = float(point_size_use)
    spatialtree._alpha = float(alpha_use)

    x_arr = np.asarray(getattr(spatialtree, "_x", np.empty((0,), dtype=np.float64)), dtype=np.float64)
    y_arr = np.asarray(getattr(spatialtree, "_y", np.empty((0,), dtype=np.float64)), dtype=np.float64)
    cluster_color_map = getattr(spatialtree, "cluster_color_map", None)
    image_rgb = getattr(spatialtree, "_image", None)

    if cluster_color_map is not None:
        for k, v in cluster_color_map.items():
            palette[int(k)] = (float(v[0]), float(v[1]), float(v[2]))
    if clone_color is not None:
        if isinstance(clone_color, str):
            clone_color_tokens = [tok.strip() for tok in str(clone_color).split(",") if tok.strip()]
        else:
            clone_color_tokens = [str(tok).strip() for tok in clone_color if str(tok).strip()]
        if not clone_color_tokens:
            raise ValueError("clone_color must provide at least one color.")
        clone_ids = [int(v) for v in np.unique(labels).tolist() if int(v) > 0]
        select_clone_spec = getattr(spatialtree, "_select_clone", None)
        if select_clone_spec is not None:
            ordered_clone_ids: List[int] = []
            groups = _parse_select_clone_groups(select_clone_spec)
            for group in groups or tuple():
                rep = int(group[0])
                if rep in clone_ids and rep not in ordered_clone_ids:
                    ordered_clone_ids.append(rep)
            for cid in clone_ids:
                if cid not in ordered_clone_ids:
                    ordered_clone_ids.append(int(cid))
            clone_ids = ordered_clone_ids
        if not clone_ids:
            raise ValueError("clone_color was provided but there are no positive clone labels to color.")
        if len(clone_color_tokens) != len(clone_ids):
            raise ValueError(
                "clone_color count does not match the displayed clone count: "
                f"got {len(clone_color_tokens)} colors for {len(clone_ids)} clones ({clone_ids})."
            )
        for cid, color_text in zip(clone_ids, clone_color_tokens):
            palette[int(cid)] = tuple(float(v) for v in mcolors.to_rgb(str(color_text)))
    cluster_color_map = palette
    spatialtree.cluster_color_map = dict(cluster_color_map)

    def _fill_axis_strips(values: np.ndarray) -> np.ndarray:
        out = np.asarray(values, dtype=np.float64).reshape(-1)
        uniq = np.unique(out)
        if uniq.size <= 1:
            return out.copy()
        vmin = float(uniq[0])
        vmax = float(uniq[-1])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            return out.copy()
        step = float(vmax - vmin) / float(max(int(uniq.size) - 1, 1))
        ranks = np.searchsorted(uniq, out)
        return (vmin + ranks.astype(np.float64) * step).astype(np.float64, copy=False)

    # ``labels`` is the current display assignment.  In particular,
    # ``select_clone`` maps every non-selected spot to display label 0, so
    # ``removeunassigned`` must filter on these labels rather than on the
    # pre-selection clone assignment.
    if not (x_arr.size == y_arr.size == labels.size):
        spatial_keep = np.ones(labels.shape, dtype=bool)
    elif bool(removeunassigned):
        spatial_keep = labels > 0
    else:
        spatial_keep = np.ones(labels.shape, dtype=bool)

    # Establish the plotting coordinate system from all spots before removing
    # unassigned points.  This keeps both the strip mapping and the displayed
    # x/y range independent of ``removeunassigned``.
    x_spatial_all = x_arr.copy()
    y_spatial_all = y_arr.copy()
    if (
        bool(fillinstrips)
        and x_spatial_all.size > 0
        and x_spatial_all.size == y_spatial_all.size
    ):
        x_spatial_all = _fill_axis_strips(x_spatial_all)
        y_spatial_all = _fill_axis_strips(y_spatial_all)
    x_spatial_plot = x_spatial_all[spatial_keep]
    y_spatial_plot = y_spatial_all[spatial_keep]
    labels_plot = labels[spatial_keep]
    if x_spatial_plot.size == labels_plot.size and y_spatial_plot.size == labels_plot.size and labels_plot.size > 0:
        plot_spatial_clones(
            x=x_spatial_plot,
            y=y_spatial_plot,
            clone_labels=labels_plot,
            image=None,
            title=f"{run_sample_id} - Monophyletic Clones",
            point_size=float(point_size_use),
            alpha=float(alpha_use),
            invert_y_axis=True,
            cluster_color_map=cluster_color_map,
            legend_loc=str(clone_legend_loc),
            axis_reference_x=x_spatial_all,
            axis_reference_y=y_spatial_all,
        )

        if image_rgb is not None:
            plot_spatial_clones(
                x=x_spatial_plot,
                y=y_spatial_plot,
                clone_labels=labels_plot,
                image=np.asarray(image_rgb),
                title=f"{run_sample_id} - Monophyletic Clones (Overlay)",
                point_size=float(point_size_use),
                alpha=float(alpha_use),
                invert_y_axis=False,
                cluster_color_map=cluster_color_map,
                legend_loc=str(clone_legend_loc),
                axis_reference_x=x_spatial_all,
                axis_reference_y=y_spatial_all,
            )
    fig, ax = plt.subplots(figsize=(11, 6))

    def leaf_ids_for_node(node_id: int) -> np.ndarray:
        start, end, _ = traversal.node_to_interval[int(node_id)]
        return np.asarray(tree.leaf_order[start : end + 1], dtype=np.int64)
    highlight_stem_color_by_node: Dict[int, Tuple[float, float, float]] = {}
    if getattr(spatialtree.clone_result, "highlight_variant", None) is not None:
        clone_nodes = np.asarray(spatialtree.clone_result.clone_nodes, dtype=np.int64).reshape(-1)
        for idx, node_id in enumerate(clone_nodes.tolist(), start=1):
            node_i = int(node_id)
            if node_i < 0:
                continue
            if int(idx) in palette:
                highlight_stem_color_by_node[node_i] = palette[int(idx)]

    def edge_color(node_id: int) -> str | Tuple[float, float, float]:
        node_leaf_ids = leaf_ids_for_node(node_id)
        node_labels = np.unique(labels[node_leaf_ids]).astype(np.int64)
        if node_labels.size == 1 and int(node_labels[0]) > 0 and int(node_labels[0]) in palette:
            return palette[int(node_labels[0])]
        if highlight_stem_color_by_node:
            return highlight_stem_color_by_node.get(int(node_id), "#9A9A9A")
        return "#9A9A9A"

    def draw_node(node_id: int) -> None:
        px = float(x_pos[int(node_id)])
        py = float(heights[int(node_id)])
        for child in traversal.children.get(int(node_id), []):
            cx = float(x_pos[int(child)])
            cy = float(heights[int(child)])
            color = edge_color(int(child))
            ax.plot([cx, cx], [cy, py], color=color, linewidth=1.5)
            ax.plot([cx, px], [py, py], color=color, linewidth=1.5)
            draw_node(int(child))
    draw_node(int(tree.root))

    segments = []
    for h, seg in spatialtree.clone_result.cut_segments:
        seg_arr = np.asarray(seg, dtype=np.int64).reshape(-1)
        if seg_arr.size > 0:
            segments.append((float(h), seg_arr))
    if not segments and spatialtree.cut_height is not None:
        segments.append((float(spatialtree.cut_height), np.arange(int(tree.n_leaves), dtype=np.int64)))
    colors = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD", "#8C564B"]
    for i, (h, seg) in enumerate(segments):
        xs = [float(x_pos[int(v)]) for v in seg.tolist() if int(v) in x_pos]
        if xs:
            ax.hlines(
                y=float(h),
                xmin=float(min(xs) - 0.5),
                xmax=float(max(xs) + 0.5),
                color=colors[i % len(colors)],
                linestyle="--",
                linewidth=1.5,
            )
    max_height = max([float(v) for v in heights.values()] + [0.0])
    y_unit = max(max_height, 1.0)
    leaf_strip_y = -0.025 * y_unit
    lower_ylim = leaf_strip_y * 2.4

    leaf_order = tree.leaf_order.astype(np.int64)
    leaf_x = np.asarray([float(x_pos[int(leaf)]) for leaf in leaf_order.tolist()], dtype=np.float64)
    leaf_labels = labels[leaf_order].astype(np.int64, copy=False)
    leaf_colors = [
        palette[int(cid)] if int(cid) > 0 and int(cid) in palette else "#BDBDBD"
        for cid in leaf_labels.tolist()
    ]
    if leaf_x.size > 0:
        ax.vlines(
            leaf_x,
            leaf_strip_y,
            0.0,
            colors=leaf_colors,
            linewidth=0.7 if int(tree.n_leaves) > 500 else 1.2,
            alpha=1.0,
            zorder=7,
        )
    if int(tree.n_leaves) <= 200:
        y_text = -0.055 * y_unit
        lower_ylim = min(lower_ylim, y_text * 2.2)
        for leaf in leaf_order.tolist():
            ax.text(
                float(x_pos[int(leaf)]),
                y_text,
                str(tree.leaf_names[int(leaf)]),
                rotation=90,
                ha="right",
                va="top",
                fontsize=6,
            )
        ax.set_xticks([])
    else:
        ax.set_xlabel("leaf index")
        ax.set_xlim(-1.0, float(tree.n_leaves))
    upper_ylim = max(max_height * 1.08, 0.02 * y_unit)
    ax.set_ylim(lower_ylim, upper_ylim)
    ax.set_title(f"{run_sample_id} - Phylogenetic Tree With Cut")
    ax.set_ylabel("distance")

    fig.tight_layout()
    plt.show()
    return spatialtree
