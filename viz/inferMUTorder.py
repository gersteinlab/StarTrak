#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import math
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, TextIO


@dataclass(eq=False)
class TreeNode:
    children: list["TreeNode"] = field(default_factory=list)
    parent: "TreeNode | None" = None
    name: str = ""
    branch_length: float = 0.0
    height: float = 0.0
    tip_count: int = 0
    linkage_id: int = -1
    depth: int = 0


@dataclass
class Mutation:
    variant: str
    row: dict[str, str]
    original_node: TreeNode
    effective_node: TreeNode
    placement: str
    source_index: int
    node_support: float | None = None
    node_set_95: str = ""
    node_range_display: str = ""
    node_range_type: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Infer mutation order from *_predict_tree.nwk, "
            "*_variant_quality_candidates.tsv, and *_RNA_var_mat.txt.gz. "
            "Mutations may be supplied in any order. MM/multimapping variants "
            "are excluded in every selection mode."
        )
    )
    parser.add_argument(
        "result_dir",
        nargs="?",
        help=(
            "spVar result directory or its final directory. "
            "Omit it when all input files are supplied explicitly."
        ),
    )
    parser.add_argument(
        "variants",
        nargs="*",
        metavar="VARIANT",
        help=(
            "Optional mutations for a small targeted check. If omitted, the default "
            "candidate set is QC-PASS spatial-diff Top N plus germline-like Top 5; "
            "VAF-only candidates are excluded unless selected as germline-like."
        ),
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Add one mutation to order. May be repeated.",
    )
    parser.add_argument(
        "--query-variant",
        action="append",
        default=[],
        help="Backward-compatible alias for --variant; may be repeated.",
    )
    parser.add_argument(
        "--variants-file",
        default=None,
        help="Text file containing one mutation per line (blank lines and # comments are ignored).",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-variants",
        action="store_true",
        help="Bypass the spatial Top-N filter and include every QC-PASS metric variant.",
    )
    parser.add_argument(
        "--metric-top-n",
        type=int,
        default=100,
        metavar="INT",
        help="QC-PASS spatial-diff Top N used by the default selection. Default: 100.",
    )
    parser.add_argument(
        "--metric-table",
        default=None,
        help=(
            "Optional *_variant_quality_candidates.tsv. By default it is resolved "
            "from the result directory's encode subdirectory."
        ),
    )
    parser.add_argument(
        "--tree-file",
        default=None,
        help="Explicit *_predict_tree.nwk input.",
    )
    parser.add_argument(
        "--variant-matrix",
        default=None,
        help=(
            "Explicit *_RNA_var_mat.txt.gz with per-spot ALT/depth values. "
            "It is auto-resolved in directory mode."
        ),
    )
    parser.add_argument(
        "--node-bootstrap",
        type=int,
        default=200,
        metavar="INT",
        help=(
            "Spot bootstrap replicates used to estimate node support and the node confidence "
            "set. Use 0 to disable. Default: 200."
        ),
    )
    parser.add_argument(
        "--node-confidence",
        type=float,
        default=0.95,
        metavar="FLOAT",
        help="Cumulative bootstrap support retained in node_set_95. Default: 0.95.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=287,
        metavar="INT",
        help="Random seed for reproducible node bootstrap. Default: 287.",
    )
    parser.add_argument(
        "--germline-top-n",
        type=int,
        default=5,
        metavar="INT",
        help=(
            "Number of slide-wide, balanced germline-like variants to rank and add to the "
            "default spatial candidate set. Default: 5."
        ),
    )
    parser.add_argument(
        "--germline-output",
        default=None,
        help=(
            "Optionally write a separate germline-like Top N ranking TSV. "
            "No separate germline file is written by default."
        ),
    )
    parser.add_argument(
        "--root-background-threshold",
        type=float,
        default=0.5,
        metavar="FLOAT",
        help=(
            "Place a mutation at the root when p_out is at least this value. "
            "Such a mutation is too prevalent outside its fitted clade to be a "
            "clade-local event. Default: 0.5."
        ),
    )
    parser.add_argument(
        "--format",
        choices=("list", "tsv"),
        default="tsv",
        help="Output plain mutation names or a detailed TSV. Default: tsv.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Mutation-order output path. By default it is written under the supplied "
            "result directory. Use - for stdout."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress diagnostics on stderr.",
    )
    args = parser.parse_args()
    for option in ("root_background_threshold", "node_confidence"):
        value = float(getattr(args, option))
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{option.replace('_', '-')} must be between 0 and 1")
    if int(args.metric_top_n) < 1:
        parser.error("--metric-top-n must be at least 1")
    if int(args.node_bootstrap) < 0:
        parser.error("--node-bootstrap cannot be negative")
    if int(args.germline_top_n) < 1:
        parser.error("--germline-top-n must be at least 1")
    if args.result_dir is None:
        required_explicit = {
            "--tree-file": args.tree_file,
            "--metric-table": args.metric_table,
            "--variant-matrix": args.variant_matrix,
        }
        missing = [name for name, value in required_explicit.items() if not value]
        if missing:
            parser.error(
                "without result_dir, explicit input mode requires " + ", ".join(missing)
            )
    return args


def canonical_variant(variant: str) -> str:
    """Normalize chr spelling without changing coordinates or alleles."""
    text = str(variant).strip()
    parts = text.split(":")
    if len(parts) < 4:
        return text.upper()
    chrom = re.sub(r"^chr", "", parts[0], flags=re.IGNORECASE).upper()
    if chrom in {"M", "MT", "CHRM"}:
        chrom = "MT"
    return ":".join([chrom, parts[1], parts[2].upper(), *[x.upper() for x in parts[3:]]])


class NewickParser:
    """Small Newick parser supporting the quoted names emitted by scipy."""

    def __init__(self, text: str):
        self.text = text.strip()
        self.index = 0

    def parse(self) -> TreeNode:
        root = self._subtree()
        self._skip_space()
        if self._peek() != ";":
            self._fail("expected ';' after the root")
        self.index += 1
        self._skip_space()
        if self.index != len(self.text):
            self._fail("unexpected text after ';'")
        return root

    def _subtree(self) -> TreeNode:
        self._skip_space()
        node = TreeNode()
        if self._peek() == "(":
            self.index += 1
            while True:
                child = self._subtree()
                child.parent = node
                node.children.append(child)
                self._skip_space()
                token = self._peek()
                if token == ",":
                    self.index += 1
                    continue
                if token == ")":
                    self.index += 1
                    break
                self._fail("expected ',' or ')' in child list")
        self._skip_space()
        node.name = self._name()
        self._skip_space()
        if self._peek() == ":":
            self.index += 1
            node.branch_length = self._number()
        return node

    def _name(self) -> str:
        if self._peek() == "'":
            self.index += 1
            pieces: list[str] = []
            while self.index < len(self.text):
                char = self.text[self.index]
                if char != "'":
                    pieces.append(char)
                    self.index += 1
                    continue
                if self.index + 1 < len(self.text) and self.text[self.index + 1] == "'":
                    pieces.append("'")
                    self.index += 2
                    continue
                self.index += 1
                return "".join(pieces)
            self._fail("unterminated quoted name")
        start = self.index
        while self.index < len(self.text) and self.text[self.index] not in ":,();":
            self.index += 1
        return self.text[start : self.index].strip()

    def _number(self) -> float:
        self._skip_space()
        start = self.index
        while self.index < len(self.text) and self.text[self.index] not in ",();":
            self.index += 1
        token = self.text[start : self.index].strip()
        try:
            return float(token)
        except ValueError:
            self._fail(f"invalid branch length {token!r}")

    def _skip_space(self) -> None:
        while self.index < len(self.text) and self.text[self.index].isspace():
            self.index += 1

    def _peek(self) -> str:
        return self.text[self.index] if self.index < len(self.text) else ""

    def _fail(self, message: str) -> None:
        context = self.text[max(0, self.index - 20) : self.index + 20]
        raise ValueError(f"Invalid Newick at character {self.index}: {message}; near {context!r}")


def annotate_tree(root: TreeNode) -> dict[int, TreeNode]:
    """Recover scipy linkage IDs by sorting internal nodes by merge height."""
    leaves: list[TreeNode] = []
    internals: list[TreeNode] = []

    def postorder(node: TreeNode, depth: int) -> None:
        node.depth = depth
        if not node.children:
            node.height = 0.0
            node.tip_count = 1
            leaves.append(node)
            return
        for child in node.children:
            postorder(child, depth + 1)
        node.height = max(child.height + child.branch_length for child in node.children)
        node.tip_count = sum(child.tip_count for child in node.children)
        internals.append(node)
    postorder(root, 0)
    for leaf_id, leaf in enumerate(leaves):
        leaf.linkage_id = leaf_id
    # scipy linkage rows (and therefore internal IDs) are ordered by merge
    # height. Python's stable sort keeps postorder deterministic for exact ties.
    for node_id, node in enumerate(
        sorted(internals, key=lambda item: item.height), start=len(leaves)
    ):
        node.linkage_id = node_id
    return {node.linkage_id: node for node in [*leaves, *internals]}


def locate_tree_input(
    result_dir: Path | None,
    explicit_tree: str | None,
) -> tuple[Path, str]:
    if explicit_tree:
        tree_path = Path(explicit_tree).expanduser().resolve()
        if not tree_path.is_file():
            raise FileNotFoundError(f"Predict tree does not exist: {tree_path}")
    else:
        if result_dir is None:
            raise ValueError("Provide result_dir or --tree-file")
        base = result_dir.expanduser().resolve()
        candidates = [base]
        if base.name != "final":
            candidates.insert(0, base / "final")
        found: list[Path] = []
        for directory in candidates:
            if directory.is_dir():
                found.extend(sorted(directory.glob("*_predict_tree.nwk")))
        found = list(dict.fromkeys(path.resolve() for path in found))
        if not found:
            raise FileNotFoundError(f"No *_predict_tree.nwk under {base}")
        if len(found) > 1:
            names = "\n  ".join(str(path) for path in found)
            raise RuntimeError(f"Multiple predict trees found; use --tree-file:\n  {names}")
        tree_path = found[0]
    suffix = "_predict_tree.nwk"
    prefix = tree_path.name[: -len(suffix)] if tree_path.name.endswith(suffix) else tree_path.stem
    return tree_path, prefix


def locate_metric_table(
    table_path: Path,
    prefix: str,
    explicit_path: str | None,
) -> Path | None:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Metric candidate table does not exist: {path}")
        return path
    result_dir = table_path.parent.parent if table_path.parent.name == "final" else table_path.parent
    encode_dir = result_dir / "encode"
    exact = encode_dir / f"{prefix}_variant_quality_candidates.tsv"
    if exact.is_file():
        return exact.resolve()
    matches = sorted(encode_dir.glob("*_variant_quality_candidates.tsv"))
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        names = "\n  ".join(str(path) for path in matches)
        raise RuntimeError(f"Multiple metric candidate tables found; use --metric-table:\n  {names}")
    return None


def locate_variant_matrix(
    table_path: Path,
    prefix: str,
    explicit_path: str | None,
) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RNA variant matrix does not exist: {path}")
        return path
    result_dir = default_result_output_dir(table_path)
    exact = result_dir / f"{prefix}_RNA_var_mat.txt.gz"
    if exact.is_file():
        return exact.resolve()
    matches = sorted(result_dir.glob("*_RNA_var_mat.txt.gz"))
    if len(matches) == 1:
        return matches[0].resolve()
    if not matches:
        raise FileNotFoundError(
            f"No *_RNA_var_mat.txt.gz under {result_dir}; use --variant-matrix"
        )
    names = "\n  ".join(str(path) for path in matches)
    raise RuntimeError(f"Multiple RNA variant matrices found; use --variant-matrix:\n  {names}")


def read_variant_matrix_counts(
    matrix_path: Path,
    variants: Iterable[str],
    *,
    root: TreeNode,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Read per-spot ALT/depth for requested variants in one matrix scan."""
    wanted = {canonical_variant(variant) for variant in variants}
    if not wanted:
        return {}
    opener = gzip.open if matrix_path.suffix == ".gz" else open
    counts: dict[str, dict[str, tuple[float, float]]] = {}
    tree_spots = set(tree_leaf_map(root))
    with opener(matrix_path, "rt") as handle:
        header_line = handle.readline()
        if not header_line:
            raise ValueError(f"RNA variant matrix is empty: {matrix_path}")
        header = header_line.rstrip("\n").split("\t")
        full_matrix = len(header) >= 4 and header[:2] == ["pileupVAR", "vcfVAR"]
        compact_matrix = len(header) >= 2 and header[0] == "Variation"
        if full_matrix:
            spots = header[3:]
        elif compact_matrix:
            spots = header[1:]
        else:
            raise ValueError(
                f"Unrecognized RNA variant matrix header in {matrix_path}: {header[:4]}"
            )
        usable = [(index, spot) for index, spot in enumerate(spots) if spot in tree_spots]
        if not usable:
            raise ValueError("RNA variant matrix and predict tree share no spot barcodes")
        for line in handle:
            if full_matrix:
                leading = line.split("\t", 3)
                if len(leading) < 4:
                    continue
                variant = leading[1]
                values_text = leading[3]
            else:
                leading = line.split("\t", 1)
                if len(leading) < 2:
                    continue
                variant = leading[0].rsplit("|", 1)[-1]
                values_text = leading[1]
            key = canonical_variant(variant)
            if key not in wanted:
                continue
            values = values_text.rstrip("\n").split("\t")
            spot_counts: dict[str, tuple[float, float]] = {}
            for index, spot in usable:
                if index >= len(values):
                    continue
                token = values[index].strip()
                if not token or "/" not in token:
                    continue
                alt_text, depth_text = token.split("/", 1)
                try:
                    alt = float(alt_text)
                    depth = float(depth_text)
                except ValueError:
                    continue
                if depth > 0.0:
                    spot_counts[spot] = (alt, depth)
            counts[key] = spot_counts
            if len(counts) == len(wanted):
                break
    missing = sorted(wanted.difference(counts))
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "" if len(missing) <= 5 else f", ... ({len(missing)} total)"
        raise KeyError(f"Variant(s) absent from RNA variant matrix: {preview}{suffix}")
    return counts


def is_multimapping_variant(
    variant: str,
    row: dict[str, str] | None = None,
) -> bool:
    """Recognize MM names and explicit type labels, not shared mm_ranking metadata."""
    if str(variant).strip().lower().startswith("mm_"):
        return True
    variant_type = str((row or {}).get("type", "")).strip().lower()
    return variant_type in {"mm", "multimapping", "multi_mapping", "multi-mapping"}


def read_metric_rows(
    metric_path: Path | None,
    *,
    excluded_mm_keys: set[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Read ordinary candidates only; MM rows never enter matrix lookup or selection."""
    if metric_path is None:
        return {}
    with metric_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or [])
        required = {"variant_id", "rank_spatial", "rank_vafrank", "status"}
        missing = required.difference(fields)
        if missing:
            raise ValueError(
                f"{metric_path} lacks required columns: {', '.join(sorted(missing))}"
            )
        metrics: dict[str, dict[str, str]] = {}
        for row in reader:
            variant = row.get("variant_id", "")
            key = canonical_variant(variant)
            if is_multimapping_variant(variant, row):
                if excluded_mm_keys is not None:
                    excluded_mm_keys.add(key)
                continue
            if key:
                metrics[key] = row
    return metrics


def optional_rank(row: dict[str, str], key: str) -> int | None:
    try:
        value = str(row.get(key, "")).strip()
        return int(float(value)) if value else None
    except (TypeError, ValueError):
        return None


def metric_source(metric: dict[str, str], top_n: int) -> str:
    spatial_rank = optional_rank(metric, "rank_spatial")
    vaf_rank = optional_rank(metric, "rank_vafrank")
    spatial = spatial_rank is not None and spatial_rank <= top_n
    vaf = vaf_rank is not None and vaf_rank <= top_n
    if spatial and vaf:
        return "spatial_diff+vaf_diff"
    if spatial:
        return "spatial_diff"
    if vaf:
        return "vaf_diff"
    return "outside_top_n"


def annotate_metric(
    row: dict[str, str],
    metric: dict[str, str] | None,
    top_n: int,
) -> None:
    if metric is None:
        row["_metric_source"] = "metric_unavailable"
        row["_metric_status"] = ""
        row["_rank_spatial"] = ""
        row["_rank_vafrank"] = ""
        row["_statistic_spatial"] = ""
        row["_statistic_vafrank"] = ""
        return
    row["_metric_source"] = metric_source(metric, top_n)
    row["_metric_status"] = metric.get("status", "")
    row["_rank_spatial"] = metric.get("rank_spatial", "")
    row["_rank_vafrank"] = metric.get("rank_vafrank", "")
    row["_statistic_spatial"] = metric.get("statistic_spatial", "")
    row["_statistic_vafrank"] = metric.get("statistic_embed", "")


def significant_metric_keys(
    metrics: dict[str, dict[str, str]],
    top_n: int,
) -> set[str]:
    return {
        key
        for key, metric in metrics.items()
        if metric.get("status", "").strip().upper() == "PASS"
        and optional_rank(metric, "rank_spatial") is not None
        and int(optional_rank(metric, "rank_spatial")) <= top_n
    }


def tree_leaf_map(root: TreeNode) -> dict[str, TreeNode]:
    leaves: dict[str, TreeNode] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.children:
            stack.extend(node.children)
        elif node.name:
            leaves[node.name.strip().replace("x", "_")] = node
    return leaves


def postorder_nodes(root: TreeNode) -> list[TreeNode]:
    ordered: list[TreeNode] = []
    stack: list[tuple[TreeNode, bool]] = [(root, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            ordered.append(node)
            continue
        stack.append((node, True))
        for child in reversed(node.children):
            stack.append((child, False))
    return ordered


def poisson_power_ll(events: float, power: float, rate: float) -> float:
    rate = min(max(rate, 1e-5), 1.0)
    return events * math.log(rate) - rate * power


def binomial_ll(alt: float, depth: float, probability: float) -> float:
    probability = min(max(probability, 1e-5), 1.0 - 1e-5)
    return alt * math.log(probability) + max(depth - alt, 0.0) * math.log1p(-probability)


def score_counts_against_tree(
    variant: str,
    spot_counts: dict[str, tuple[float, float]],
    *,
    root: TreeNode,
) -> dict[str, str]:
    ordered = postorder_nodes(root)
    n_spots = root.tip_count
    minimum_size = max(3, int(math.ceil(0.06 * n_spots)))
    maximum_size = max(minimum_size, int(math.floor(0.70 * n_spots)))
    branches = sorted(
        (
            node
            for node in ordered
            if node is not root and minimum_size <= node.tip_count <= maximum_size
        ),
        key=lambda node: node.linkage_id,
    )
    is_mt = canonical_variant(variant).startswith("MT:")
    first: dict[TreeNode, float] = {}
    second: dict[TreeNode, float] = {}
    negative: dict[TreeNode, float] = {}
    total_alt = 0.0
    total_depth = 0.0
    covered_spots = 0
    for node in ordered:
        if not node.children:
            alt, depth = spot_counts.get(node.name.strip().replace("x", "_"), (0.0, 0.0))
            total_alt += alt
            total_depth += depth
            covered_spots += int(depth > 0.0)
            if is_mt:
                first[node] = alt
                second[node] = depth
                negative[node] = 0.0
            elif depth > 0.0 and alt > 0.0:
                alt_clipped = min(alt, depth)
                power = (alt_clipped / (alt_clipped + 3.0)) * (alt_clipped / depth)
                first[node] = power
                second[node] = power
                negative[node] = 0.0
            elif depth > 0.0:
                power = depth / (depth + 3.0)
                first[node] = 0.0
                second[node] = power
                negative[node] = power
            else:
                first[node] = second[node] = negative[node] = 0.0
            continue
        first[node] = sum(first[child] for child in node.children)
        second[node] = sum(second[child] for child in node.children)
        negative[node] = sum(negative[child] for child in node.children)
    best_node: TreeNode | None = None
    best_score = -math.inf
    best_p_in = 0.0
    best_p_out = 0.0
    if is_mt:
        total_wt = max(total_depth - total_alt, 0.0)
        valid_variant = total_alt > 0.0 and total_wt > 0.0 and total_depth > 0.0
        p_all = (total_alt + 0.5) / (total_depth + 1.0) if total_depth > 0.0 else 0.5
        null_score = binomial_ll(total_alt, total_depth, p_all)
        total_power = total_depth
        for node in branches if valid_variant else []:
            in_alt, in_depth = first[node], second[node]
            out_alt, out_depth = total_alt - in_alt, total_depth - in_depth
            if in_depth <= 0.0 or out_depth <= 0.0:
                continue
            p_in = (in_alt + 0.5) / (in_depth + 1.0)
            p_out = (out_alt + 0.5) / (out_depth + 1.0)
            if p_in <= p_out:
                continue
            score = binomial_ll(in_alt, in_depth, p_in) + binomial_ll(out_alt, out_depth, p_out)
            if score > best_score:
                best_node, best_score, best_p_in, best_p_out = node, score, p_in, p_out
    else:
        total_hits = first[root]
        total_power = second[root]
        total_negative_power = negative[root]
        valid_variant = total_hits > 0.0 and total_power > 0.0 and total_negative_power > 0.0
        p_all = min(max((total_hits + 0.5) / (total_power + 1.0), 1e-5), 1.0)
        null_score = poisson_power_ll(total_hits, total_power, p_all)
        for node in branches if valid_variant else []:
            in_hits, in_power = first[node], second[node]
            out_hits, out_power = total_hits - in_hits, total_power - in_power
            if in_power <= 0.0 or out_power <= 0.0 or in_hits <= 0.0:
                continue
            p_in = min(max((in_hits + 0.5) / (in_power + 1.0), 1e-5), 1.0)
            p_out = min(max((out_hits + 0.5) / (out_power + 1.0), 1e-5), 1.0)
            if p_in <= p_out:
                continue
            score = poisson_power_ll(in_hits, in_power, p_in) + poisson_power_ll(
                out_hits, out_power, p_out
            )
            if score > best_score:
                best_node, best_score, best_p_in, best_p_out = node, score, p_in, p_out
    admission_reason = "rescored_metric_top_n"
    if best_node is None:
        # This is still a completed negative test: the mutation has evidence,
        # but no allowed clade is enriched over its background. Keep it in the
        # output as unresolved/root-wide instead of silently dropping it.
        best_node = root
        best_score = null_score
        best_p_in = p_all
        best_p_out = p_all
        admission_reason = "rescored_no_enriched_branch"
    llr = max(best_score - null_score, 0.0)
    penalty = 0.5 * math.log(total_power + 1.0)
    return {
        "variant_id": f"metric_rescore|{variant}",
        "variant": variant,
        "list_source": "metric_rescore",
        "weight": "0",
        "selected_995": "0",
        "best_node": str(best_node.linkage_id),
        "best_branch_size": str(best_node.tip_count),
        "llr": f"{llr:.12g}",
        "penalty": f"{penalty:.12g}",
        "llr_margin": f"{llr - penalty:.12g}",
        "p_in": f"{best_p_in:.12g}",
        "p_out": f"{best_p_out:.12g}",
        "sum_alt": f"{total_alt:.12g}",
        "sum_wt": f"{total_depth - total_alt:.12g}",
        "covered_positions": str(covered_spots),
        "tree_admitted": "0",
        "tree_admission_round": "0",
        "tree_admission_reason": admission_reason,
    }


def node_evidence_scores(
    variant: str,
    spot_counts: dict[str, tuple[float, float]],
    *,
    root: TreeNode,
    spot_weights: dict[str, int] | None = None,
) -> dict[TreeNode, float]:
    """Return penalized evidence for root and every enriched allowed clade.

    Root is the one-rate/global model. Each non-root node is the two-rate
    inside/outside model with the same extra-parameter penalty used by the
    predict stage. This makes root a genuine competing placement instead of a
    post-hoc p_out threshold correction.
    """
    ordered = postorder_nodes(root)
    n_spots = root.tip_count
    minimum_size = max(3, int(math.ceil(0.06 * n_spots)))
    maximum_size = max(minimum_size, int(math.floor(0.70 * n_spots)))
    branches = [
        node
        for node in ordered
        if node is not root and minimum_size <= node.tip_count <= maximum_size
    ]
    is_mt = canonical_variant(variant).startswith("MT:")
    first: dict[TreeNode, float] = {}
    second: dict[TreeNode, float] = {}
    negative: dict[TreeNode, float] = {}

    for node in ordered:
        if node.children:
            first[node] = sum(first[child] for child in node.children)
            second[node] = sum(second[child] for child in node.children)
            negative[node] = sum(negative[child] for child in node.children)
            continue
        spot = node.name.strip().replace("x", "_")
        multiplier = 1 if spot_weights is None else int(spot_weights.get(spot, 0))
        alt, depth = spot_counts.get(spot, (0.0, 0.0))
        alt *= multiplier
        depth *= multiplier
        if is_mt:
            first[node], second[node], negative[node] = alt, depth, 0.0
        elif depth > 0.0 and alt > 0.0:
            alt_clipped = min(alt, depth)
            # Recalculate the per-spot sufficient statistic before applying
            # bootstrap multiplicity; otherwise duplicated reads, rather than
            # duplicated spots, would be simulated.
            raw_alt, raw_depth = spot_counts.get(spot, (0.0, 0.0))
            raw_alt = min(raw_alt, raw_depth)
            power = (raw_alt / (raw_alt + 3.0)) * (raw_alt / raw_depth)
            first[node] = multiplier * power
            second[node] = multiplier * power
            negative[node] = 0.0
        elif depth > 0.0:
            raw_depth = spot_counts.get(spot, (0.0, 0.0))[1]
            power = raw_depth / (raw_depth + 3.0)
            first[node] = 0.0
            second[node] = multiplier * power
            negative[node] = multiplier * power
        else:
            first[node] = second[node] = negative[node] = 0.0
    if is_mt:
        total_alt = first[root]
        total_depth = second[root]
        p_all = (total_alt + 0.5) / (total_depth + 1.0) if total_depth > 0.0 else 0.5
        null_score = binomial_ll(total_alt, total_depth, p_all)
        scores = {root: null_score}
        if total_alt <= 0.0 or total_depth <= total_alt:
            return scores
        penalty = 0.5 * math.log(total_depth + 1.0)
        for node in branches:
            in_alt, in_depth = first[node], second[node]
            out_alt, out_depth = total_alt - in_alt, total_depth - in_depth
            if in_depth <= 0.0 or out_depth <= 0.0:
                continue
            p_in = (in_alt + 0.5) / (in_depth + 1.0)
            p_out = (out_alt + 0.5) / (out_depth + 1.0)
            if p_in <= p_out:
                continue
            scores[node] = (
                binomial_ll(in_alt, in_depth, p_in)
                + binomial_ll(out_alt, out_depth, p_out)
                - penalty
            )
        return scores
    total_hits = first[root]
    total_power = second[root]
    total_negative_power = negative[root]
    p_all = min(max((total_hits + 0.5) / (total_power + 1.0), 1e-5), 1.0)
    null_score = poisson_power_ll(total_hits, total_power, p_all)
    scores = {root: null_score}
    if total_hits <= 0.0 or total_power <= 0.0 or total_negative_power <= 0.0:
        return scores
    penalty = 0.5 * math.log(total_power + 1.0)
    for node in branches:
        in_hits, in_power = first[node], second[node]
        out_hits, out_power = total_hits - in_hits, total_power - in_power
        if in_power <= 0.0 or out_power <= 0.0 or in_hits <= 0.0:
            continue
        p_in = min(max((in_hits + 0.5) / (in_power + 1.0), 1e-5), 1.0)
        p_out = min(max((out_hits + 0.5) / (out_power + 1.0), 1e-5), 1.0)
        if p_in <= p_out:
            continue
        scores[node] = (
            poisson_power_ll(in_hits, in_power, p_in)
            + poisson_power_ll(out_hits, out_power, p_out)
            - penalty
        )
    return scores


def best_evidence_node(scores: dict[TreeNode, float]) -> TreeNode:
    # Prefer a shallower placement on an exact score tie.
    return max(
        scores,
        key=lambda node: (scores[node], -node.depth, node.tip_count, -node.linkage_id),
    )


def node_path(node: TreeNode) -> list[TreeNode]:
    path: list[TreeNode] = []
    cursor: TreeNode | None = node
    while cursor is not None:
        path.append(cursor)
        cursor = cursor.parent
    return list(reversed(path))


def format_node_confidence_set(
    selected_nodes: list[TreeNode],
) -> tuple[str, str, str]:
    """Compress selected nodes to endpoints and expand each endpoint path.

    For selected nested nodes 1,2,3, an unselected node 0 between 1 and 2,
    and root R above node 1, the endpoint set is ``{1,3}`` while the display
    range is the complete route ``{R,1,0,2,3}``. Parallel chains are emitted
    as consecutive brace groups, each starting at root.
    """
    selected = list(dict.fromkeys(selected_nodes))
    if not selected:
        return "", "", ""
    deepest = [
        node
        for node in selected
        if not any(node is not other and is_ancestor(node, other) for other in selected)
    ]
    chains: list[tuple[TreeNode, TreeNode, list[TreeNode]]] = []
    for end in deepest:
        selected_ancestors = [node for node in selected if is_ancestor(node, end)]
        start = min(selected_ancestors, key=lambda node: node.depth)
        # Display the complete route from the true root to each deepest
        # endpoint. Do not truncate the path at the shallowest 95%-set node.
        full_path = node_path(end)
        chains.append((start, end, full_path))
    chains.sort(key=lambda item: tuple(node.linkage_id for node in node_path(item[1])))

    endpoint_groups: list[str] = []
    display_groups: list[str] = []
    for start, end, full_path in chains:
        endpoints = [start.linkage_id]
        if end is not start:
            endpoints.append(end.linkage_id)
        endpoint_groups.append("{" + ",".join(map(str, endpoints)) + "}")
        display_groups.append(
            "{" + ",".join(str(node.linkage_id) for node in full_path) + "}"
        )
    range_type = "same_lineage" if len(chains) == 1 else "branched"
    return "".join(endpoint_groups), "".join(display_groups), range_type


def estimate_node_uncertainty(
    variant: str,
    spot_counts: dict[str, tuple[float, float]],
    *,
    root: TreeNode,
    bootstrap_n: int,
    confidence: float,
    seed: int,
) -> tuple[TreeNode, float | None, str, str, str]:
    full_scores = node_evidence_scores(variant, spot_counts, root=root)
    full_best = best_evidence_node(full_scores)
    if bootstrap_n <= 0:
        endpoints, display, range_type = format_node_confidence_set([full_best])
        return full_best, None, endpoints, display, range_type
    leaves = sorted(tree_leaf_map(root))
    stable_hash = int.from_bytes(
        hashlib.sha256(canonical_variant(variant).encode()).digest()[:8], "big"
    )
    rng = random.Random(int(seed) ^ stable_hash)
    best_counts: dict[TreeNode, int] = {}
    for _ in range(bootstrap_n):
        multiplicities = [0] * len(leaves)
        for _ in leaves:
            multiplicities[rng.randrange(len(leaves))] += 1
        spot_weights = dict(zip(leaves, multiplicities))
        scores = node_evidence_scores(
            variant,
            spot_counts,
            root=root,
            spot_weights=spot_weights,
        )
        best = best_evidence_node(scores)
        best_counts[best] = best_counts.get(best, 0) + 1
    support_by_node = {
        node: count / float(bootstrap_n) for node, count in best_counts.items()
    }
    support = support_by_node.get(full_best, 0.0)
    ranked = sorted(
        support_by_node,
        key=lambda node: (
            -support_by_node[node],
            -full_scores.get(node, -math.inf),
            node.depth,
            node.linkage_id,
        ),
    )
    selected: list[TreeNode] = []
    cumulative = 0.0
    for node in ranked:
        selected.append(node)
        cumulative += support_by_node[node]
        if cumulative + 1e-12 >= confidence:
            break
    if full_best not in selected:
        selected.append(full_best)
    endpoints, display, range_type = format_node_confidence_set(selected)
    return full_best, support, endpoints, display, range_type


def annotate_node_uncertainty(
    mutations: list[Mutation],
    *,
    root: TreeNode,
    counts: dict[str, dict[str, tuple[float, float]]],
    bootstrap_n: int,
    confidence: float,
    seed: int,
) -> int:
    if not mutations:
        return 0
    for mutation in mutations:
        key = canonical_variant(mutation.variant)
        best, support, endpoints, display, range_type = estimate_node_uncertainty(
            mutation.variant,
            counts.get(key, {}),
            root=root,
            bootstrap_n=bootstrap_n,
            confidence=confidence,
            seed=seed,
        )
        mutation.effective_node = best
        mutation.placement = "node_supported_root" if best is root else "node_supported_clade"
        mutation.node_support = support
        mutation.node_set_95 = endpoints
        mutation.node_range_display = display
        mutation.node_range_type = range_type
    return len(mutations)


def as_float(row: dict[str, str], key: str, default: float = math.nan) -> float:
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return default


GERMLINE_FIELDS = [
    "germline_rank",
    "variant",
    "germline_score",
    "coverage_fraction",
    "allele_balance",
    "spatial_uniformity",
    "slide_wide_alt_signal",
    "p_in",
    "p_out",
    "sum_alt",
    "sum_wt",
    "covered_positions",
    "tree_admitted",
]


def rank_germline_like(
    rows: Iterable[dict[str, str]],
    *,
    n_spots: int,
    top_n: int,
) -> list[dict[str, str]]:
    """Rank variants whose ALT and WT evidence are balanced and slide-wide.

    This is deliberately labelled germline-*like*: it is an operational spatial
    score, not a matched-normal germline call. Coverage, allele balance, ALT
    prevalence on both sides of the best split, and inside/outside uniformity
    contribute equally on the log/geometric-mean scale.
    """
    best_by_variant: dict[str, tuple[float, dict[str, str]]] = {}
    for row in rows:
        alt = as_float(row, "sum_alt", 0.0)
        wt = as_float(row, "sum_wt", 0.0)
        covered = as_float(row, "covered_positions", 0.0)
        p_in = as_float(row, "p_in", 0.0)
        p_out = as_float(row, "p_out", 0.0)
        if alt <= 0.0 or wt <= 0.0 or n_spots <= 0:
            continue
        coverage = min(max(covered / float(n_spots), 0.0), 1.0)
        allele_balance = 2.0 * min(alt, wt) / (alt + wt)
        high = max(p_in, p_out)
        low = min(p_in, p_out)
        spatial_uniformity = low / high if high > 0.0 else 0.0
        slide_wide_alt = min(max(low, 0.0), 1.0)
        components = (coverage, allele_balance, spatial_uniformity, slide_wide_alt)
        if min(components) <= 0.0:
            score = 0.0
        else:
            score = math.exp(sum(math.log(value) for value in components) / 4.0)
        result = {
            "variant": row.get("variant", ""),
            "germline_score": f"{score:.6f}",
            "coverage_fraction": f"{coverage:.6f}",
            "allele_balance": f"{allele_balance:.6f}",
            "spatial_uniformity": f"{spatial_uniformity:.6f}",
            "slide_wide_alt_signal": f"{slide_wide_alt:.6f}",
            "p_in": row.get("p_in", ""),
            "p_out": row.get("p_out", ""),
            "sum_alt": row.get("sum_alt", ""),
            "sum_wt": row.get("sum_wt", ""),
            "covered_positions": row.get("covered_positions", ""),
            "tree_admitted": row.get("tree_admitted", ""),
        }
        key = canonical_variant(result["variant"])
        previous = best_by_variant.get(key)
        if previous is None or score > previous[0]:
            best_by_variant[key] = (score, result)
    ranked = sorted(
        best_by_variant.values(),
        key=lambda pair: (-pair[0], canonical_variant(pair[1]["variant"])),
    )[:top_n]
    output: list[dict[str, str]] = []
    for rank, (_, result) in enumerate(ranked, start=1):
        result["germline_rank"] = str(rank)
        output.append(result)
    return output


def write_germline_output(rows: list[dict[str, str]], handle: TextIO) -> None:
    writer = csv.DictWriter(
        handle, delimiter="\t", fieldnames=GERMLINE_FIELDS, lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)


def validate_node_mapping(rows: Iterable[dict[str, str]], nodes: dict[int, TreeNode]) -> None:
    problems: list[str] = []
    for row in rows:
        try:
            node_id = int(row["best_node"])
            expected_size = int(float(row["best_branch_size"]))
        except (KeyError, TypeError, ValueError):
            continue
        node = nodes.get(node_id)
        if node is None or node.tip_count != expected_size:
            actual = "missing" if node is None else str(node.tip_count)
            problems.append(f"node {node_id}: TSV size={expected_size}, tree size={actual}")
            if len(problems) == 5:
                break
    if problems:
        details = "; ".join(problems)
        raise ValueError(
            "Could not reconstruct linkage node IDs from the Newick tree. "
            f"The tree/table pair may not match ({details})."
        )


def read_variant_file(path: Path) -> list[str]:
    variants: list[str] = []
    with path.expanduser().open() as handle:
        for line in handle:
            token = line.split("#", 1)[0].strip()
            if token:
                variants.append(token.split()[0])
    return variants


def select_rows(
    rows: list[dict[str, str]],
    requested: list[str],
    *,
    metrics: dict[str, dict[str, str]],
    metric_top_n: int,
    all_variants: bool,
    germline_keys: set[str],
) -> list[tuple[int, dict[str, str]]]:
    for row in rows:
        annotate_metric(
            row,
            metrics.get(canonical_variant(row["variant"])),
            metric_top_n,
        )
    if requested:
        by_key: dict[str, list[tuple[int, dict[str, str]]]] = {}
        for index, row in enumerate(rows):
            by_key.setdefault(canonical_variant(row["variant"]), []).append((index, row))
        selected: list[tuple[int, dict[str, str]]] = []
        missing: list[str] = []
        seen: set[str] = set()
        for variant in requested:
            key = canonical_variant(variant)
            if key in seen:
                continue
            seen.add(key)
            matches = by_key.get(key, [])
            if not matches:
                missing.append(variant)
                continue
            # Prefer the strongest duplicate if the matrix contains aliases.
            chosen = max(
                matches,
                key=lambda pair: as_float(pair[1], "llr_margin", -math.inf),
            )
            chosen[1]["_selection_source"] = "targeted"
            selected.append(chosen)
        if missing:
            raise KeyError(
                "Mutation(s) absent from the metric table/RNA matrix: " + ", ".join(missing)
            )
        return selected
    if all_variants:
        for row in rows:
            row["_selection_source"] = "all_qc_pass_metrics"
        return list(enumerate(rows))

    # The quality-candidate table is authoritative. The default set is QC-PASS
    # spatial Top N only; a VAF-only candidate is intentionally excluded. The
    # RNA matrix supplies the per-spot values used to recompute placement.
    if not metrics:
        selected = list(enumerate(rows))
        for _, row in selected:
            row["_selection_source"] = "metric_unavailable"
        return selected
    available = {canonical_variant(row["variant"]) for row in rows}
    expected = significant_metric_keys(metrics, metric_top_n)
    missing_from_matrix = sorted(expected.difference(available))
    if missing_from_matrix:
        preview = ", ".join(missing_from_matrix[:5])
        suffix = "" if len(missing_from_matrix) <= 5 else f", ... ({len(missing_from_matrix)} total)"
        raise ValueError(f"Spatial Top-N variants missing after matrix scoring: {preview}{suffix}")
    selected: list[tuple[int, dict[str, str]]] = []
    for index, row in enumerate(rows):
        key = canonical_variant(row["variant"])
        metric = metrics.get(key, {})
        spatial_rank = optional_rank(metric, "rank_spatial")
        is_spatial = (
            row.get("_metric_status", "").strip().upper() == "PASS"
            and spatial_rank is not None
            and spatial_rank <= metric_top_n
        )
        is_germline = key in germline_keys
        if not is_spatial and not is_germline:
            continue
        if is_spatial and is_germline:
            row["_selection_source"] = "spatial_top_n+germline_like"
        elif is_spatial:
            row["_selection_source"] = "spatial_top_n"
        else:
            row["_selection_source"] = "germline_like"
        selected.append((index, row))
    return selected


def build_mutations(
    selected: Iterable[tuple[int, dict[str, str]]],
    nodes: dict[int, TreeNode],
    root: TreeNode,
    root_background_threshold: float,
) -> list[Mutation]:
    mutations: list[Mutation] = []
    for source_index, row in selected:
        try:
            original_node = nodes[int(row["best_node"])]
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"Invalid best_node for mutation {row.get('variant', '?')}: {row.get('best_node', '')!r}"
            ) from exc
        p_out = as_float(row, "p_out", -math.inf)
        if row.get("tree_admission_reason") == "rescored_no_enriched_branch":
            effective_node = root
            placement = "unresolved_no_enriched_branch"
        elif p_out >= root_background_threshold:
            effective_node = root
            placement = "root_like_high_background"
        else:
            effective_node = original_node
            placement = "tree_clade"
        mutations.append(
            Mutation(
                variant=row["variant"],
                row=row,
                original_node=original_node,
                effective_node=effective_node,
                placement=placement,
                source_index=source_index,
            )
        )
    return mutations


def mutation_sort_key(mutation: Mutation) -> tuple[float | int | str, ...]:
    # Ancestors necessarily have a smaller depth. Within a single/parallel stage,
    # prevalence and input table position provide deterministic display order but
    # are not interpreted as ancestry.
    p_out = as_float(mutation.row, "p_out", -math.inf)
    p_in = as_float(mutation.row, "p_in", -math.inf)
    return (
        mutation.effective_node.depth,
        -mutation.effective_node.tip_count,
        -p_out,
        -p_in,
        mutation.source_index,
        mutation.variant,
    )


def is_ancestor(ancestor: TreeNode, descendant: TreeNode) -> bool:
    node: TreeNode | None = descendant
    while node is not None:
        if node is ancestor:
            return True
        node = node.parent
    return False


def relation(earlier: TreeNode, later: TreeNode) -> str:
    if earlier is later:
        return "same_clade_unresolved"
    if is_ancestor(earlier, later):
        return "upstream_to_downstream"
    if is_ancestor(later, earlier):
        return "downstream_to_upstream"
    return "parallel_branches"


TSV_FIELDS = [
    "order_rank",
    "variant",
    "best_node",
    "support",
    "node_set_95",
    "node_range_display",
]


def write_output(mutations: list[Mutation], output_format: str, handle: TextIO) -> None:
    if output_format == "list":
        for mutation in mutations:
            handle.write(mutation.variant + "\n")
        return
    writer = csv.DictWriter(handle, delimiter="\t", fieldnames=TSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for rank, mutation in enumerate(mutations, start=1):
        writer.writerow(
            {
                "order_rank": rank,
                "variant": mutation.variant,
                "best_node": mutation.effective_node.linkage_id,
                "support": (
                    "" if mutation.node_support is None else f"{mutation.node_support:.6f}"
                ),
                "node_set_95": mutation.node_set_95,
                "node_range_display": mutation.node_range_display,
            }
        )


def report_diagnostics(
    mutations: list[Mutation],
    tree_path: Path,
    metric_path: Path | None,
    matrix_path: Path,
    prefix: str,
) -> None:
    root_placements = sum(mutation.effective_node.parent is None for mutation in mutations)
    spatial_only = sum(m.row.get("_metric_source") == "spatial_diff" for m in mutations)
    vaf_only = sum(m.row.get("_metric_source") == "vaf_diff" for m in mutations)
    both = sum(m.row.get("_metric_source") == "spatial_diff+vaf_diff" for m in mutations)
    germline_added = sum(
        m.row.get("_selection_source") == "germline_like" for m in mutations
    )
    print(f"[inferMUTorder] sample={prefix}", file=sys.stderr)
    print(f"[inferMUTorder] tree={tree_path}", file=sys.stderr)
    print(
        f"[inferMUTorder] metrics={metric_path if metric_path is not None else 'unavailable'}",
        file=sys.stderr,
    )
    print(f"[inferMUTorder] variant_matrix={matrix_path}", file=sys.stderr)
    print(
        f"[inferMUTorder] mutations={len(mutations)} "
        f"(spatial-only={spatial_only}, vaf-only={vaf_only}, both={both}, "
        f"germline-only-added={germline_added}); "
        f"matrix-scored={len(mutations)}, root placements={root_placements}",
        file=sys.stderr,
    )
    if len(mutations) <= 20:
        print(
            "[inferMUTorder] inferred: " + " -> ".join(mutation.variant for mutation in mutations),
            file=sys.stderr,
        )
    ambiguous: list[str] = []
    for left, right in zip(mutations, mutations[1:]):
        pair_relation = relation(left.effective_node, right.effective_node)
        if pair_relation != "upstream_to_downstream":
            ambiguous.append(f"{left.variant} / {right.variant}: {pair_relation}")
    if ambiguous:
        print(
            "[inferMUTorder] note: the display order is not a fully resolved linear lineage; "
            "same-clade and parallel mutations are tied.",
            file=sys.stderr,
        )
        for message in ambiguous[:5]:
            print(f"[inferMUTorder]   {message}", file=sys.stderr)
        if len(ambiguous) > 5:
            print(f"[inferMUTorder]   ... {len(ambiguous) - 5} more ties", file=sys.stderr)


def default_result_output_dir(table_path: Path) -> Path:
    """Return the sample result directory, one level above ``final`` when present."""
    return table_path.parent.parent if table_path.parent.name == "final" else table_path.parent


def main() -> int:
    args = parse_args()
    try:
        tree_path, prefix = locate_tree_input(
            Path(args.result_dir) if args.result_dir is not None else None,
            args.tree_file,
        )
        metric_path = locate_metric_table(tree_path, prefix, args.metric_table)
        if metric_path is None:
            raise FileNotFoundError(
                "No *_variant_quality_candidates.tsv found; use --metric-table"
            )
        excluded_mm_keys: set[str] = set()
        metrics = read_metric_rows(metric_path, excluded_mm_keys=excluded_mm_keys)
        if excluded_mm_keys and not args.quiet:
            print(
                f"[inferMUTorder] excluded {len(excluded_mm_keys)} MM/multimapping "
                "metric variant(s) before selection and matrix lookup",
                file=sys.stderr,
            )
        matrix_path = locate_variant_matrix(tree_path, prefix, args.variant_matrix)
        root = NewickParser(tree_path.read_text()).parse()
        nodes = annotate_tree(root)

        requested = [*args.variants, *args.variant, *args.query_variant]
        if args.variants_file:
            requested.extend(read_variant_file(Path(args.variants_file)))
        if requested:
            ordinary_requested = [
                variant for variant in requested
                if not is_multimapping_variant(variant)
                and canonical_variant(variant) not in excluded_mm_keys
            ]
            skipped_mm = len(requested) - len(ordinary_requested)
            if skipped_mm and not args.quiet:
                print(
                    f"[inferMUTorder] ignored {skipped_mm} requested MM/multimapping variant(s)",
                    file=sys.stderr,
                )
            if not ordinary_requested:
                raise ValueError("All requested variants are MM/multimapping and were excluded")
            requested = ordinary_requested
        requested_keys = {canonical_variant(variant) for variant in requested}
        missing_requested = sorted(requested_keys.difference(metrics))
        if missing_requested:
            raise KeyError(
                "Mutation(s) absent from metric table: " + ", ".join(missing_requested)
            )
        pass_keys = {
            key
            for key, metric in metrics.items()
            if metric.get("status", "").strip().upper() == "PASS"
        }
        score_keys = requested_keys if requested else pass_keys
        if not args.quiet:
            print(
                f"[inferMUTorder] reading per-spot ALT/depth for {len(score_keys)} "
                f"metric variant(s) from {matrix_path}...",
                file=sys.stderr,
            )
        matrix_counts = read_variant_matrix_counts(
            matrix_path,
            [metrics[key]["variant_id"] for key in score_keys],
            root=root,
        )
        rows: list[dict[str, str]] = []
        for key, metric in metrics.items():
            if key not in score_keys:
                continue
            variant = metric["variant_id"]
            row = score_counts_against_tree(
                variant,
                matrix_counts[key],
                root=root,
            )
            row["list_source"] = "variant_matrix"
            row["tree_admitted"] = ""
            row["tree_admission_reason"] = "matrix_recomputed"
            rows.append(row)
        germline_rows = (
            []
            if requested
            else rank_germline_like(
                [row for row in rows if canonical_variant(row["variant"]) in pass_keys],
                n_spots=root.tip_count,
                top_n=int(args.germline_top_n),
            )
        )
        germline_keys = {canonical_variant(row["variant"]) for row in germline_rows}
        validate_node_mapping(rows, nodes)
        selected = select_rows(
            rows,
            requested,
            metrics=metrics,
            metric_top_n=int(args.metric_top_n),
            all_variants=bool(args.all_variants),
            germline_keys=germline_keys,
        )
        mutations = build_mutations(
            selected,
            nodes,
            root,
            root_background_threshold=float(args.root_background_threshold),
        )
        if not mutations:
            raise ValueError("No mutations matched the requested/default selection")
        node_scored = 0
        if int(args.node_bootstrap) > 0:
            if not args.quiet:
                print(
                    f"[inferMUTorder] estimating node support with "
                    f"{int(args.node_bootstrap)} spot bootstrap replicates...",
                    file=sys.stderr,
                )
            node_scored = annotate_node_uncertainty(
                mutations,
                root=root,
                counts=matrix_counts,
                bootstrap_n=int(args.node_bootstrap),
                confidence=float(args.node_confidence),
                seed=int(args.bootstrap_seed),
            )
        mutations.sort(key=mutation_sort_key)

        result_output_dir = default_result_output_dir(tree_path)
        if args.germline_output:
            germline_path = Path(args.germline_output).expanduser()
            germline_path.parent.mkdir(parents=True, exist_ok=True)
            with germline_path.open("w", newline="") as handle:
                write_germline_output(germline_rows, handle)
            if not args.quiet:
                print(f"[inferMUTorder] wrote {germline_path.resolve()}", file=sys.stderr)
        if not args.quiet:
            report_diagnostics(mutations, tree_path, metric_path, matrix_path, prefix)
            print(
                f"[inferMUTorder] node-confidence scored={node_scored}; "
                f"germline-like Top {len(germline_rows)}: "
                + ", ".join(row["variant"] for row in germline_rows),
                file=sys.stderr,
            )
        if args.output == "-":
            write_output(mutations, args.format, sys.stdout)
        else:
            suffix = "tsv" if args.format == "tsv" else "txt"
            output_path = (
                Path(args.output).expanduser()
                if args.output
                else result_output_dir / f"{prefix}_inferred_mutation_order.{suffix}"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", newline="") as handle:
                write_output(mutations, args.format, handle)
            if not args.quiet:
                print(f"[inferMUTorder] wrote {output_path.resolve()}", file=sys.stderr)
        return 0
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"inferMUTorder.py: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
