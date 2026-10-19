#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
rna_cnv_fragment_matrix.py

No-normal, gene-window RNA-CNV-like fragment matrix builder.

Pipeline:
  raw counts
    -> low-expression filtering
    -> library-size normalization to median library size
    -> log2(x + 1)
    -> per-gene centering by the all-cell mean
    -> clipping
    -> chromosome-wise pyramidal smoothing using a gene-count window
    -> fragment/window-by-cell matrix

No normal/reference cells are used. Output values are relative expression-shift
signals centered against all cells, not absolute tumor-vs-normal CNV calls.

This is an original standalone implementation. It does not import, call,
translate, or copy source code from inferCNV or any other CNV caller.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def guess_sep(path: str, override: Optional[str]) -> str:
    if override is not None:
        return "\t" if override == "\\t" else override
    low = str(path).lower()
    return "," if low.endswith((".csv", ".csv.gz", ".csv.bgz")) else "\t"


def read_expression_matrix(path: str, sep: Optional[str]) -> pd.DataFrame:
    expr = pd.read_csv(path, sep=guess_sep(path, sep), index_col=0)
    expr.index = expr.index.astype(str)
    expr.columns = expr.columns.astype(str)
    if expr.empty:
        raise ValueError("Expression matrix is empty.")
    try:
        expr = expr.apply(pd.to_numeric, errors="raise")
    except Exception as exc:
        raise ValueError("Expression matrix must contain numeric values after the first gene-ID column.") from exc
    return expr


def maybe_transpose_expression(expr: pd.DataFrame, pos_genes: pd.Series) -> Tuple[pd.DataFrame, bool]:
    gene_ids = pd.Index(pos_genes.astype(str))
    row_overlap = int(pd.Index(expr.index.astype(str)).intersection(gene_ids).size)
    col_overlap = int(pd.Index(expr.columns.astype(str)).intersection(gene_ids).size)
    if col_overlap > row_overlap:
        warnings.warn(
            (
                "Expression matrix appears to be spot-by-gene "
                f"(row gene overlap={row_overlap}, column gene overlap={col_overlap}); transposing."
            ),
            RuntimeWarning,
        )
        return expr.T, True
    return expr, False


def gene_position_input_is_annotation(path: str) -> bool:
    low = str(path).lower()
    return low.endswith((".gtf", ".gtf.gz", ".gff", ".gff.gz", ".gff3", ".gff3.gz"))


def open_text_maybe_gzip(path: str):
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def resolve_duplicate_genes(expr: pd.DataFrame, action: str) -> pd.DataFrame:
    if not expr.index.has_duplicates:
        return expr
    n_dup = int(expr.index.duplicated(keep=False).sum())
    warnings.warn(f"Expression matrix has {n_dup} duplicated gene rows; resolving with '{action}'.", RuntimeWarning)
    if action == "sum":
        return expr.groupby(level=0, sort=False).sum()
    if action == "mean":
        return expr.groupby(level=0, sort=False).mean()
    if action == "first":
        return expr.loc[~expr.index.duplicated(keep="first"), :]
    raise ValueError(f"Unsupported duplicate-gene action: {action}")


def finalize_gene_positions(pos: pd.DataFrame) -> pd.DataFrame:
    pos = pos.loc[:, ["gene", "chr", "start", "end"]].copy()
    pos["gene"] = pos["gene"].astype(str)
    pos["chr"] = pos["chr"].astype(str)
    pos["start"] = pd.to_numeric(pos["start"], errors="coerce")
    pos["end"] = pd.to_numeric(pos["end"], errors="coerce")
    pos = pos.dropna(subset=["gene", "chr", "start", "end"])
    pos["start"] = pos["start"].astype(np.int64)
    pos["end"] = pos["end"].astype(np.int64)

    bad = pos["end"] < pos["start"]
    if bad.any():
        warnings.warn(f"Dropping {int(bad.sum())} genes with end < start.", RuntimeWarning)
        pos = pos.loc[~bad, :]

    if pos["gene"].duplicated().any():
        n_dup = int(pos["gene"].duplicated(keep=False).sum())
        warnings.warn(f"Gene-position table has {n_dup} duplicated gene IDs; keeping the first coordinate.", RuntimeWarning)
        pos = pos.drop_duplicates(subset="gene", keep="first")

    if pos.empty:
        raise ValueError("No valid gene positions remain.")
    return pos


def parse_annotation_attributes(text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for raw_item in text.strip().strip(";").split(";"):
        item = raw_item.strip()
        if not item:
            continue
        if "=" in item and '"' not in item:
            key, value = item.split("=", 1)
        else:
            parts = item.split(None, 1)
            if len(parts) != 2:
                continue
            key, value = parts
        attrs[str(key).strip()] = str(value).strip().strip('"')
    return attrs


def strip_gene_id_version(value: str) -> str:
    return re.sub(r"\.\d+$", "", str(value).strip())


def parse_annotation_gene_positions(path: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    with open_text_maybe_gzip(path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, _source, feature, start_text, end_text, _score, _strand, _frame, attr_text = fields[:9]
            feature_key = str(feature).strip().lower()
            if feature_key != "gene":
                continue
            try:
                start = int(start_text)
                end = int(end_text)
            except ValueError:
                continue
            attrs = parse_annotation_attributes(attr_text)
            gene_id = attrs.get("gene_id") or attrs.get("ID")
            gene_name = attrs.get("gene_name") or attrs.get("Name")
            if not gene_id and not gene_name:
                continue
            rows.append(
                {
                    "gene_id": "" if not gene_id else str(gene_id),
                    "gene_id_noversion": "" if not gene_id else strip_gene_id_version(gene_id),
                    "gene_name": "" if not gene_name else str(gene_name),
                    "chr": str(chrom),
                    "start": int(start),
                    "end": int(end),
                }
            )

    if not rows:
        raise ValueError(
            "No gene coordinates could be parsed from annotation: "
            f"{path}. Expected 'gene' features with gene_id and/or gene_name attributes."
        )
    return pd.DataFrame(rows)


def choose_annotation_gene_label(expr: pd.DataFrame, pos: pd.DataFrame) -> str:
    row_ids = pd.Index(expr.index.astype(str))
    col_ids = pd.Index(expr.columns.astype(str))
    best_label = ""
    best_key = (-1, -1, -1)

    for label_col in ("gene_id", "gene_id_noversion", "gene_name"):
        if label_col not in pos.columns:
            continue
        labels = pos[label_col].astype(str)
        labels = labels[labels != ""]
        if labels.empty:
            continue
        label_ids = pd.Index(labels)
        row_overlap = int(row_ids.intersection(label_ids).size)
        col_overlap = int(col_ids.intersection(label_ids).size)
        best_axis_overlap = max(row_overlap, col_overlap)
        tie_break = 2 if label_col == "gene_id" else (1 if label_col == "gene_id_noversion" else 0)
        key = (best_axis_overlap, row_overlap + col_overlap, tie_break)
        if key > best_key:
            best_key = key
            best_label = label_col

    if not best_label or best_key[0] == 0:
        raise ValueError(
            "No overlapping genes between expression matrix and annotation-derived gene positions. "
            "The expression matrix should use gene_id or gene_name values that match the annotation "
            "(gene_id matching also supports annotation version suffix stripping, e.g. ENSG...5 -> ENSG...)."
        )
    return best_label


def read_gene_positions_from_annotation(path: str, expr: pd.DataFrame) -> pd.DataFrame:
    pos = parse_annotation_gene_positions(path)
    gene_label = choose_annotation_gene_label(expr, pos)
    selected = pos.loc[:, [gene_label, "chr", "start", "end"]].copy()
    selected.columns = ["gene", "chr", "start", "end"]
    return finalize_gene_positions(selected)


def read_gene_positions(
    path: str,
    sep: Optional[str],
    gene_col: str,
    chr_col: str,
    start_col: str,
    end_col: str,
    expr: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if gene_position_input_is_annotation(path):
        if expr is None:
            raise ValueError("Annotation-based gene-position parsing requires the expression matrix for gene_id/gene_name detection.")
        return read_gene_positions_from_annotation(path, expr)

    pos = pd.read_csv(path, sep=guess_sep(path, sep))
    required = [gene_col, chr_col, start_col, end_col]
    missing = [x for x in required if x not in pos.columns]
    if missing:
        raise ValueError(f"Gene-position table is missing column(s): {missing}. Found: {list(pos.columns)}")

    pos = pos.loc[:, required].copy()
    pos.columns = ["gene", "chr", "start", "end"]
    return finalize_gene_positions(pos)


def chromosome_sort_key(chrom: str) -> Tuple[int, str]:
    raw = str(chrom)
    x = raw[3:] if raw.lower().startswith("chr") else raw
    xu = x.upper()
    if x.isdigit():
        return int(x), ""
    if xu == "X":
        return 23, ""
    if xu == "Y":
        return 24, ""
    if xu in {"M", "MT"}:
        return 25, ""
    return 1000, raw


def genomic_order(pos: pd.DataFrame) -> np.ndarray:
    ranks = np.array([chromosome_sort_key(x)[0] for x in pos["chr"].values], dtype=np.int64)
    fallback = np.array([chromosome_sort_key(x)[1] for x in pos["chr"].values], dtype=object)
    return np.lexsort((pos["gene"].values, pos["end"].values, pos["start"].values, fallback, ranks))


def normalize_log2(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.any(counts < 0):
        raise ValueError("Raw count matrix contains negative values.")
    lib = counts.sum(axis=0)
    positive_lib_mask = lib > 0
    zero_lib_mask = ~positive_lib_mask
    if not np.any(positive_lib_mask):
        raise ValueError("All cells/samples have zero total counts.")
    if np.any(zero_lib_mask):
        bad = np.where(zero_lib_mask)[0][:10].tolist()
        warnings.warn(
            "Treating "
            f"{int(zero_lib_mask.sum())} cells/samples with zero total counts as NaN during CNV normalization. "
            f"First bad column indices: {bad}",
            RuntimeWarning,
        )
    target = float(np.median(lib[positive_lib_mask]))
    normalized = np.full(counts.shape, np.nan, dtype=np.float64)
    normalized[:, positive_lib_mask] = counts[:, positive_lib_mask] / lib[positive_lib_mask].reshape(1, -1) * target
    return np.log2(normalized + 1.0), zero_lib_mask


def pyramidal_smooth_one_chromosome(mat: np.ndarray, window_genes: int) -> np.ndarray:
    if window_genes < 1:
        raise ValueError("--window-genes must be >= 1.")
    if window_genes % 2 == 0:
        raise ValueError("--window-genes must be odd, e.g. 51, 101, 151.")

    n_genes, _ = mat.shape
    half = (window_genes - 1) // 2
    out = np.zeros_like(mat, dtype=np.float64)
    denom = np.zeros((n_genes, 1), dtype=np.float64)

    for offset in range(-half, half + 1):
        weight = float(half + 1 - abs(offset))
        if offset < 0:
            src = slice(0, n_genes + offset)
            dst = slice(-offset, n_genes)
            valid_len = n_genes + offset
        elif offset > 0:
            src = slice(offset, n_genes)
            dst = slice(0, n_genes - offset)
            valid_len = n_genes - offset
        else:
            src = slice(0, n_genes)
            dst = slice(0, n_genes)
            valid_len = n_genes
        if valid_len <= 0:
            continue
        out[dst, :] += weight * mat[src, :]
        denom[dst, 0] += weight

    denom[denom == 0] = np.nan
    return out / denom


def metadata_for_chromosome(pos_chr: pd.DataFrame, window_genes: int) -> pd.DataFrame:
    genes = pos_chr["gene"].to_numpy(dtype=object)
    chrs = pos_chr["chr"].to_numpy(dtype=object)
    starts = pos_chr["start"].to_numpy(dtype=np.int64)
    ends = pos_chr["end"].to_numpy(dtype=np.int64)
    half = (window_genes - 1) // 2
    rows = []
    for i in range(len(pos_chr)):
        left = max(0, i - half)
        right = min(len(pos_chr) - 1, i + half)
        frag_start = int(starts[left : right + 1].min())
        frag_end = int(ends[left : right + 1].max())
        rows.append(
            {
                "fragment_id": f"{chrs[i]}:{frag_start}-{frag_end}|center={genes[i]}",
                "chr": chrs[i],
                "start": frag_start,
                "end": frag_end,
                "center_gene": genes[i],
                "center_start": int(starts[i]),
                "center_end": int(ends[i]),
                "n_genes": int(right - left + 1),
                "smoothing_method": "pyramidal",
                "window_genes": int(window_genes),
            }
        )
    return pd.DataFrame(rows)


def smooth_by_chromosome(
    centered: np.ndarray,
    pos: pd.DataFrame,
    window_genes: int,
    threads: int = 1,
) -> Tuple[np.ndarray, pd.DataFrame]:
    smoothed = np.zeros_like(centered, dtype=np.float64)
    chrom_array = pos["chr"].to_numpy(dtype=object)
    chrom_blocks = []

    for chrom in pd.unique(pos["chr"]):
        idx = np.where(chrom_array == chrom)[0]
        if idx.size == 0:
            continue
        chr_mat = centered[idx, :]
        chr_pos = pos.iloc[idx, :].reset_index(drop=True)
        chrom_blocks.append((idx, chr_mat, chr_pos))

    if not chrom_blocks:
        raise ValueError("No chromosome blocks available for smoothing.")

    worker_count = max(1, int(threads))

    def smooth_block(block: tuple[np.ndarray, np.ndarray, pd.DataFrame]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        idx, chr_mat, chr_pos = block
        return idx, pyramidal_smooth_one_chromosome(chr_mat, window_genes), metadata_for_chromosome(chr_pos, window_genes)

    metadata_chunks = []
    if worker_count == 1 or len(chrom_blocks) == 1:
        for idx, chr_mat, chr_pos in chrom_blocks:
            smoothed[idx, :] = pyramidal_smooth_one_chromosome(chr_mat, window_genes)
            metadata_chunks.append(metadata_for_chromosome(chr_pos, window_genes))
    else:
        with ThreadPoolExecutor(max_workers=min(worker_count, len(chrom_blocks))) as executor:
            for idx, smoothed_block, metadata in executor.map(smooth_block, chrom_blocks):
                smoothed[idx, :] = smoothed_block
                metadata_chunks.append(metadata)

    return smoothed, pd.concat(metadata_chunks, axis=0, ignore_index=True)


def build_matrix(args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    if args.smooth_method != "pyramidal":
        raise ValueError("This simplified version only supports --smooth-method pyramidal.")
    if args.window_genes % 2 == 0:
        raise ValueError("--window-genes must be odd.")

    expr = read_expression_matrix(args.expr, args.expr_sep)
    n_input_genes, n_input_cells = expr.shape
    expr = resolve_duplicate_genes(expr, args.duplicate_gene_action)
    n_after_dups = expr.shape[0]

    pos = read_gene_positions(
        args.gene_pos,
        args.gene_pos_sep,
        args.gene_col,
        args.chr_col,
        args.start_col,
        args.end_col,
        expr=expr,
    )
    expr, expr_transposed = maybe_transpose_expression(expr, pos["gene"])
    common = pd.Index(expr.index).intersection(pd.Index(pos["gene"]))
    if len(common) == 0:
        raise ValueError("No overlapping genes between expression matrix and gene-position table.")

    expr = expr.loc[common, :]
    pos = pos.set_index("gene").loc[common, :].reset_index().rename(columns={"index": "gene"})
    n_after_match = expr.shape[0]

    excluded = {x.strip() for x in args.exclude_chromosomes.split(",") if x.strip()}
    if excluded:
        keep_chr = ~pos["chr"].isin(excluded)
        expr = expr.loc[keep_chr.to_numpy(), :]
        pos = pos.loc[keep_chr, :].reset_index(drop=True)
    n_after_chr = expr.shape[0]

    if not args.skip_low_expression_filter:
        raw = expr.to_numpy(dtype=np.float64, copy=False)
        keep_mean = np.nanmean(raw, axis=1) >= args.cutoff
        keep_cells = np.sum(raw > 0, axis=1) >= args.min_cells_per_gene
        keep = keep_mean & keep_cells
        if keep.sum() == 0:
            raise ValueError("All genes were removed by filtering. Lower --cutoff or --min-cells-per-gene.")
        expr = expr.iloc[keep, :]
        pos = pos.iloc[keep, :].reset_index(drop=True)
    n_after_filter = expr.shape[0]

    order = genomic_order(pos)
    expr = expr.iloc[order, :]
    pos = pos.iloc[order, :].reset_index(drop=True)

    counts = expr.to_numpy(dtype=np.float64, copy=True)
    log_expr, zero_lib_mask = normalize_log2(counts)
    centered = log_expr - np.nanmean(log_expr, axis=1)[:, None]
    centered = np.clip(centered, -float(args.clip_value), float(args.clip_value))

    smoothed, metadata = smooth_by_chromosome(centered, pos, args.window_genes, threads=args.threads)
    if np.any(zero_lib_mask):
        smoothed[:, zero_lib_mask] = 0.0
    fragment_matrix = pd.DataFrame(smoothed, index=metadata["fragment_id"].astype(str).values, columns=expr.columns.astype(str))

    stats = {
        "n_input_genes": int(n_input_genes),
        "n_input_cells": int(n_input_cells),
        "expression_transposed": bool(expr_transposed),
        "n_genes_after_duplicate_handling": int(n_after_dups),
        "n_genes_after_annotation_match": int(n_after_match),
        "n_genes_after_chromosome_exclusion": int(n_after_chr),
        "n_genes_after_expression_filter": int(n_after_filter),
        "n_zero_count_cells_zero_filled": int(zero_lib_mask.sum()),
        "n_output_fragments": int(fragment_matrix.shape[0]),
    }
    return fragment_matrix, metadata, stats


def write_outputs(fragment_matrix: pd.DataFrame, metadata: pd.DataFrame, args: argparse.Namespace, stats: dict) -> None:
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    matrix_path = str(out_prefix) + (".fragment_log2fc.tsv" if args.no_gzip_output else ".fragment_log2fc.tsv.gz")

    compression = None if args.no_gzip_output else "gzip"
    fragment_matrix.to_csv(matrix_path, sep="\t", float_format="%.8g", compression=compression)

    print(f"Wrote matrix:   {matrix_path}", file=sys.stderr)
    if not args.matrix_only:
        metadata_path = str(out_prefix) + ".fragments.tsv"
        params_path = str(out_prefix) + ".params.json"
        metadata.to_csv(metadata_path, sep="\t", index=False)
        payload = {
            "config": vars(args),
            "stats": stats,
            "matrix_file": matrix_path,
            "metadata_file": metadata_path,
            "value_scale": "smoothed_all_cell_centered_log2_expression_shift",
            "normal_reference_used": False,
            "row_definition": "gene-centered overlapping chromosome-wise pyramidal window",
            "interpretation_warning": "Values are centered against all cells, so CNVs shared by most cells can be attenuated or removed.",
        }
        with open(params_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        print(f"Wrote metadata: {metadata_path}", file=sys.stderr)
        print(f"Wrote params:   {params_path}", file=sys.stderr)
    print(json.dumps(stats, indent=2), file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a no-normal gene-window RNA-CNV-like fragment-by-cell matrix.")
    parser.add_argument("--expr", required=True, help="Dense raw count matrix, genes x cells; first column is gene ID.")
    parser.add_argument("--gene-pos", required=True, help="Gene-position TSV or GTF/GFF annotation.")
    parser.add_argument("--out-prefix", required=True, help="Output prefix.")
    parser.add_argument("--expr-sep", default=None, help="Expression table separator. Default: infer from extension; use '\\t' for tab.")
    parser.add_argument("--gene-pos-sep", default=None, help="Gene-position table separator. Default: infer from extension; use '\\t' for tab.")
    parser.add_argument("--gene-col", default="gene", help="Gene-position gene column name.")
    parser.add_argument("--chr-col", default="chr", help="Gene-position chromosome column name.")
    parser.add_argument("--start-col", default="start", help="Gene-position start column name.")
    parser.add_argument("--end-col", default="end", help="Gene-position end column name.")
    parser.add_argument("--cutoff", type=float, default=0.1, help="Minimum mean raw count for genes to keep.")
    parser.add_argument("--min-cells-per-gene", type=int, default=3, help="Minimum cells/samples with raw count > 0 for genes to keep.")
    parser.add_argument("--skip-low-expression-filter", action="store_true", help="Disable low-expression filtering.")
    parser.add_argument("--duplicate-gene-action", choices=["sum", "mean", "first"], default="sum", help="How to resolve duplicated gene rows.")
    parser.add_argument("--clip-value", type=float, default=3.0, help="Clip centered log2 shifts to +/- this value.")
    parser.add_argument("--smooth-method", choices=["pyramidal"], default="pyramidal", help="Only pyramidal gene-window smoothing is supported.")
    parser.add_argument("--window-genes", type=int, default=101, help="Odd gene-count window length, e.g. 51, 101, 151.")
    parser.add_argument("--exclude-chromosomes", default="", help="Comma-separated chromosomes to exclude, e.g. 'chrM,MT,M,chrX,chrY'.")
    parser.add_argument("--no-gzip-output", action="store_true", help="Write uncompressed matrix TSV instead of .tsv.gz.")
    parser.add_argument("--matrix-only", action="store_true", help="Write only the CNV matrix file and skip metadata/params side outputs.")
    parser.add_argument("--threads", type=int, default=1, help="Chromosome-parallel worker count used during CNV smoothing.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if int(args.threads) < 1:
        print("ERROR: --threads must be >= 1.", file=sys.stderr)
        return 1
    try:
        fragment_matrix, metadata, stats = build_matrix(args)
        write_outputs(fragment_matrix, metadata, args, stats)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
