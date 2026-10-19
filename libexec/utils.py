#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.io import mmread
from sklearn.neighbors import NearestNeighbors


TENX_POS_COLS = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def open_output(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "wt")
    return open(path, "wt")


def find_one(base_dir: Path, candidates: Iterable[str]) -> Path:
    for name in candidates:
        path = base_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing required file in {base_dir}: tried {list(candidates)}")


def make_unique(names: List[str]) -> List[str]:
    counts: Dict[str, int] = {}
    out: List[str] = []
    for name in names:
        if name not in counts:
            counts[name] = 1
            out.append(name)
        else:
            counts[name] += 1
            out.append(f"{name}_{counts[name]}")
    return out


def read_features(path: Path) -> List[str]:
    genes: List[str] = []
    with open_text(path) as handle:
        for line in handle:
            value = line.rstrip("\n")
            if not value:
                continue
            parts = value.split("\t")
            genes.append(parts[0].strip())
    if not genes:
        raise ValueError(f"No features read from {path}")
    return make_unique(genes)


def read_barcodes(path: Path) -> List[str]:
    barcodes: List[str] = []
    with open_text(path) as handle:
        for line in handle:
            value = line.strip()
            if value:
                barcodes.append(value)
    if not barcodes:
        raise ValueError(f"No barcodes read from {path}")
    return barcodes


def load_tissue_positions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=",", header=None, low_memory=False)
    if df.shape[1] < 6:
        raise ValueError(f"{path} must contain at least 6 columns, got {df.shape[1]}.")
    df = df.iloc[:, :6].copy()
    df.columns = TENX_POS_COLS

    first_barcode = str(df.iloc[0]["barcode"]).strip().lower()
    if first_barcode in {"barcode", "barcodes"}:
        df = df.iloc[1:].copy()

    for col in ["in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df["barcode"] = df["barcode"].astype(str).str.strip()
    return df


def load_scalefactors(path: Path) -> Dict[str, float]:
    with open_text(path) as handle:
        data = json.load(handle)
    for key in ["tissue_hires_scalef", "tissue_lowres_scalef"]:
        if key not in data:
            raise ValueError(f"{path} missing required key: {key}")
    return data


def load_meta(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", low_memory=False)
    cols = list(df.columns)
    if cols not in (["spot"], ["pixel"], ["spot", "tumor"], ["pixel", "tumor"]):
        raise ValueError(
            f"{path} header mismatch. Expected exact columns/order: "
            f"['spot'] or ['spot', 'tumor'] ('pixel' is also accepted). Got: {cols}"
        )
    return df.rename(columns={cols[0]: "spot"})


def normalize_name(value: str, strip_cell_suffix: bool) -> str:
    text = str(value)
    if strip_cell_suffix:
        text = re.sub(r"-\d+$", "", text)
    return text


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", low_memory=False, dtype=str)
    known_spot_cols = {"Sample", "sample", "spot", "Spot", "cell", "Cell", "barcode", "Barcode"}
    known_label_cols = {"Label", "label", "cluster", "Cluster", "clone", "Clone"}
    if any(c in known_spot_cols for c in df.columns) and any(c in known_label_cols for c in df.columns):
        spot_col = next(c for c in df.columns if c in known_spot_cols)
        label_col = next(c for c in df.columns if c in known_label_cols)
        out = df.loc[:, [spot_col, label_col]].copy()
        out.columns = ["spot", "label"]
        return out

    df = pd.read_csv(path, sep="\t", header=None, low_memory=False, dtype=str)
    if df.shape[1] < 2:
        raise ValueError(f"Label file must have at least two columns: {path}")
    out = df.iloc[:, :2].copy()
    out.columns = ["spot", "label"]
    return out


def write_subset_matrix(
    *,
    input_path: Path,
    output_path: Path,
    keep_norm_spots: List[str],
    strip_cell_suffix: bool,
    drop_normalized_duplicates: bool,
) -> Dict[str, object]:
    keep_set = set(keep_norm_spots)
    in_opener = gzip.open if str(input_path).endswith(".gz") else open
    out_opener = gzip.open if str(output_path).endswith(".gz") else open

    with in_opener(input_path, "rt", encoding="utf-8") as fin:
        header = fin.readline().rstrip("\n").split("\t")
        meta = header[:3]
        cells = header[3:]
        norm_cells = [normalize_name(c, strip_cell_suffix) for c in cells]
        dup_mask = pd.Series(norm_cells).duplicated(keep=False).to_numpy()
        keep_idx: List[int] = []
        for i, norm in enumerate(norm_cells):
            if drop_normalized_duplicates and bool(dup_mask[i]):
                continue
            if norm in keep_set:
                keep_idx.append(i)

        with out_opener(output_path, "wt", encoding="utf-8") as fout:
            fout.write("\t".join(meta + [norm_cells[i] for i in keep_idx]) + "\n")
            for line in fin:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                row = parts[:3] + [parts[3 + i] if 3 + i < len(parts) else "" for i in keep_idx]
                fout.write("\t".join(row) + "\n")

    return {
        "matrix_input_cells": int(len(cells)),
        "matrix_input_unique_normalized_cells": int(pd.Series(norm_cells).nunique()),
        "matrix_duplicate_normalized_groups": int(pd.Series(norm_cells)[pd.Series(norm_cells).duplicated(keep=False)].nunique()),
        "matrix_output_cells": int(len(keep_idx)),
    }


PIXEL_RE = re.compile(r"^\d+[_x]\d+$")
CELL_RE = re.compile(r"\d+/\d+")  # sparse token matcher
MT_CHROMS = {"M", "MT", "CHRM", "CHRMT"}


def norm_pixel_name(s: str) -> str:
    return str(s).strip().replace("x", "_")


def detect_pixel_start(header: Sequence[str]) -> int:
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
    for i, h in enumerate(header_list):
        if PIXEL_RE.match(norm_pixel_name(h)):
            return i
    # Fallback: assume first column is meta and pixels start at col 1
    return 1


def _pick_predict_score(df: pd.DataFrame) -> Tuple[pd.Series, str]:
    if "highlight_score" in df.columns:
        s = pd.to_numeric(df["highlight_score"], errors="coerce").fillna(0.0)
        return s.astype(float), "highlight_score"

    if "min_moran_like_lcb95_padjust" in df.columns:
        padj = pd.to_numeric(df["min_moran_like_lcb95_padjust"], errors="coerce")
        score = -np.log10(padj.clip(lower=1e-300)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return score.astype(float), "min_moran_like_lcb95_padjust"

    if "prob" in df.columns:
        s = pd.to_numeric(df["prob"], errors="coerce").fillna(0.0)
        return s.astype(float), "prob"

    if {"local_concentration", "dispersion", "graph_smoothness"}.issubset(df.columns):
        conc = pd.to_numeric(df["local_concentration"], errors="coerce").fillna(0.0)
        disp = pd.to_numeric(df["dispersion"], errors="coerce").fillna(conc.min() if len(conc) > 0 else 0.0)
        smooth = pd.to_numeric(df["graph_smoothness"], errors="coerce").fillna(0.0)
        score = 0.5 * conc - 0.3 * disp + 0.2 * smooth
        return score.astype(float), "dispersion_combo"

    if {"local_concentration", "dispersion"}.issubset(df.columns):
        conc = pd.to_numeric(df["local_concentration"], errors="coerce").fillna(0.0)
        disp = pd.to_numeric(df["dispersion"], errors="coerce").fillna(conc.min() if len(conc) > 0 else 0.0)
        score = conc - 0.5 * disp
        return score.astype(float), "dispersion_pair"

    if {"logOR", "touched_ratio"}.issubset(df.columns):
        logor = pd.to_numeric(df["logOR"], errors="coerce").fillna(0.0)
        touched = pd.to_numeric(df["touched_ratio"], errors="coerce").fillna(0.0)
        score = 0.5 * logor + 0.5 * touched
        return score.astype(float), "gate_combo"

    if "tumor_ml_based_enrich" in df.columns:
        somatic = (
            df["tumor_ml_based_enrich"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"1", "true", "t", "yes", "y"})
        )
        return somatic.astype(float), "tumor_ml_based_enrich"

    if "Somatic" in df.columns:
        somatic = (
            df["Somatic"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"1", "true", "t", "yes", "y"})
        )
        return somatic.astype(float), "Somatic"

    return pd.Series(np.ones(df.shape[0], dtype=float), index=df.index), "uniform"


def _is_truthy_token(value: object) -> bool:
    token = str(value).strip().lower()
    return token in {"1", "true", "t", "yes", "y"}


def _infer_predicted_positive_mask(df: pd.DataFrame) -> pd.Series:
    if "tumor_ml_based_enrich" in df.columns:
        mask = df["tumor_ml_based_enrich"].map(_is_truthy_token)
        return mask.fillna(False).astype(bool)
    if "Somatic" in df.columns:
        mask = df["Somatic"].map(_is_truthy_token)
        return mask.fillna(False).astype(bool)
    if "predicted_somatic" in df.columns:
        mask = df["predicted_somatic"].map(_is_truthy_token)
        return mask.fillna(False).astype(bool)
    if "predicted_label" in df.columns:
        mask = df["predicted_label"].astype(str).str.strip().str.lower().eq("somatic")
        return mask.fillna(False).astype(bool)
    return pd.Series(np.zeros(df.shape[0], dtype=bool), index=df.index)


def rank_variants_after_prediction(
    *,
    pred_tsv: str,
    matrix_path: str,
    output_path: str,
    embedding_tsv: Optional[str],
    spot_meta_tsv: Optional[str] = None,
    label_meta_tsv: Optional[str] = None,
    knn_k: int = 15,
    mt_min_sum_alt: int = 30,
    mt_min_sum_wt: int = 30,
) -> str:
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from spVarpy.utils import (
        build_highlight_ranking_spaces,
        load_highlight_xy_space,
        score_selected_variants_for_highlight,
    )

    pred_df = pd.read_csv(pred_tsv, sep="\t", low_memory=False)
    if "variant" not in pred_df.columns:
        raise ValueError(f"rank_variants_after_prediction expects a 'variant' column: {pred_tsv}")

    pred_work = pred_df.copy()
    pred_work["variant"] = pred_work["variant"].astype(str)
    predict_score, predict_score_col = _pick_predict_score(pred_work)
    pred_work["predict_score"] = pd.to_numeric(predict_score, errors="coerce")
    pred_work["predict_true"] = _infer_predicted_positive_mask(pred_work).astype(bool)

    pred_summary = (
        pred_work.groupby("variant", as_index=False)
        .agg(
            predict_true=("predict_true", "max"),
            predict_score=("predict_score", "max"),
        )
        .copy()
    )
    predict_true_lookup = {
        str(row.variant): bool(row.predict_true)
        for row in pred_summary.itertuples(index=False)
    }
    predict_score_lookup = {
        str(row.variant): float(row.predict_score) if np.isfinite(row.predict_score) else np.nan
        for row in pred_summary.itertuples(index=False)
    }

    stream = open_text_maybe_gzip(matrix_path)
    close_fn = getattr(stream, "close", None)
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
        spot_names = [norm_pixel_name(x) for x in header[pstart:]]
        header_lower = [str(x).strip().lower() for x in header]
        if "variation" in header_lower:
            variant_col = header_lower.index("variation")
        elif "vcfvar" in header_lower:
            variant_col = header_lower.index("vcfvar")
        elif pstart > 1:
            variant_col = 1
        else:
            variant_col = 0

        spaces = build_highlight_ranking_spaces(
            embedding_source="trained",
            embedding_tsv=embedding_tsv,
            spot_meta_tsv=spot_meta_tsv,
            patho_img=None,
            spot_names=spot_names,
            knn_k=int(knn_k),
        )
        if "xy" not in spaces and label_meta_tsv is not None and str(label_meta_tsv).strip() != str(spot_meta_tsv).strip():
            try:
                xy_space = load_highlight_xy_space(
                    spot_meta_tsv=label_meta_tsv,
                    spot_names=spot_names,
                    knn_k=int(knn_k),
                )
            except Exception:
                xy_space = None
            if xy_space is not None:
                spaces["xy"] = xy_space

        candidate_variant_ids: List[str] = []
        candidate_groups: List[str] = []
        selection_scores: List[float] = []
        ad_rows: List[np.ndarray] = []
        dp_rows: List[np.ndarray] = []
        candidate_meta_rows: List[Dict[str, object]] = []
        seen_variants: Dict[str, int] = {}

        for line_no, line in enumerate(iterator, start=2):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", pstart)
            if len(parts) < pstart:
                continue
            variant_id = str(parts[variant_col]).strip() if variant_col < len(parts) else ""
            if variant_id == "":
                continue
            if variant_id in seen_variants:
                raise ValueError(
                    f"Duplicate variation in var matrix: {variant_id} "
                    f"(first line {seen_variants[variant_id]}, repeated line {line_no})"
                )
            seen_variants[variant_id] = int(line_no)

            chrom = variant_id.split(":", 1)[0].strip().upper()
            if chrom.startswith("CHR"):
                chrom = chrom[3:]
            is_mt = chrom in MT_CHROMS

            predict_true = bool(predict_true_lookup.get(variant_id, False))
            if not predict_true and not is_mt:
                continue

            rest = parts[pstart] if len(parts) == pstart + 1 else ""
            ad = np.zeros((len(spot_names),), dtype=np.float32)
            dp = np.zeros((len(spot_names),), dtype=np.float32)
            tab_count = 0
            last = 0
            for match in CELL_RE.finditer(rest):
                a, b = match.span()
                tab_count += rest.count("\t", last, a)
                spot_idx = tab_count
                last = b
                if spot_idx < 0 or spot_idx >= len(spot_names):
                    continue
                alt, depth = _parse_mn_from_slice(rest, a, b)
                if depth <= 0:
                    continue
                ad[spot_idx] = float(alt)
                dp[spot_idx] = float(depth)

            wt = np.maximum(dp - ad, 0.0)
            sum_alt = float(ad.sum())
            sum_wt = float(wt.sum())
            mt_depth_pass = bool(is_mt and sum_alt >= float(mt_min_sum_alt) and sum_wt >= float(mt_min_sum_wt))
            if not predict_true and not mt_depth_pass:
                continue

            candidate_variant_ids.append(variant_id)
            candidate_groups.append("mt" if is_mt else "autosome")
            selection_scores.append(float(predict_score_lookup.get(variant_id, np.nan)))
            ad_rows.append(ad)
            dp_rows.append(dp)

            if predict_true and mt_depth_pass:
                candidate_reason = "predict_true_and_mt_depth_pass"
            elif predict_true:
                candidate_reason = "predict_true"
            else:
                candidate_reason = "mt_depth_pass"
            candidate_meta_rows.append(
                {
                    "variant": variant_id,
                    "variant_group": "mt" if is_mt else "autosome",
                    "predict_true": bool(predict_true),
                    "mt_depth_pass": bool(mt_depth_pass),
                    "candidate_reason": candidate_reason,
                    "predict_score_source": str(predict_score_col),
                }
            )
    finally:
        if callable(close_fn):
            close_fn()

    if candidate_variant_ids:
        ad_mat = np.stack(ad_rows, axis=0).astype(np.float32)
        dp_mat = np.stack(dp_rows, axis=0).astype(np.float32)
        rank_df = score_selected_variants_for_highlight(
            variant_ids=candidate_variant_ids,
            ad=ad_mat,
            dp=dp_mat,
            spaces=spaces,
            variant_groups=candidate_groups,
            selection_scores=selection_scores,
        )
        meta_df = pd.DataFrame(candidate_meta_rows)
        rank_df = rank_df.merge(
            meta_df,
            on=["variant", "variant_group"],
            how="left",
            validate="one_to_one",
        )
    else:
        rank_df = pd.DataFrame(
            columns=[
                "variant",
                "variant_group",
                "selection_score",
                "sum_alt",
                "sum_wt",
                "sum_depth",
                "n_observed_spots",
                "embed_moran_like",
                "embed_moran_like_lcb95",
                "embed_moran_like_scaled",
                "xy_moran_like",
                "xy_moran_like_lcb95",
                "xy_moran_like_scaled",
                "highlight_score",
                "predict_true",
                "mt_depth_pass",
                "candidate_reason",
                "predict_score_source",
            ]
        )

    if "selection_score" in rank_df.columns:
        rank_df["predict_score"] = pd.to_numeric(rank_df["selection_score"], errors="coerce")
    if not rank_df.empty:
        rank_df["highlight_rank"] = np.arange(1, int(rank_df.shape[0]) + 1, dtype=np.int32)
    else:
        rank_df["highlight_rank"] = pd.Series(dtype=np.int32)

    preferred_cols = [
        "variant",
        "variant_group",
        "candidate_reason",
        "predict_true",
        "mt_depth_pass",
        "predict_score_source",
        "predict_score",
        "selection_score",
        "sum_alt",
        "sum_wt",
        "sum_depth",
        "n_observed_spots",
        "embed_moran_like",
        "embed_moran_like_lcb95",
        "embed_moran_like_scaled",
        "xy_moran_like",
        "xy_moran_like_lcb95",
        "xy_moran_like_scaled",
        "highlight_score",
        "highlight_rank",
    ]
    keep_cols = [col for col in preferred_cols if col in rank_df.columns]
    other_cols = [col for col in rank_df.columns if col not in keep_cols]
    out_df = rank_df.loc[:, keep_cols + other_cols].copy()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, sep="\t", index=False)
    return str(out)


def _parse_mn_from_slice(s: str, a: int, b: int) -> Tuple[int, int]:
    """
    Parse "m/n" from s[a:b] without allocating a substring.

    Returns (m, n) with m clipped into [0, n].
    """
    if b - a <= 0:
        return (0, 0)

    # Fast path for the most common case.
    if (b - a) == 3 and s[a] == "0" and s[a + 1] == "/" and s[a + 2] == "0":
        return (0, 0)

    m = 0
    n = 0
    i = a

    while i < b and s[i] != "/":
        ch = s[i]
        if "0" <= ch <= "9":
            m = m * 10 + (ord(ch) - 48)
        else:
            return (0, 0)
        i += 1

    if i >= b or s[i] != "/":
        return (0, 0)
    i += 1

    while i < b:
        ch = s[i]
        if "0" <= ch <= "9":
            n = n * 10 + (ord(ch) - 48)
        else:
            break
        i += 1

    if m < 0:
        m = 0
    if n < 0:
        n = 0
    if m > n:
        m = n
    return (m, n)


def load_embedding(embedding_tsv: Union[str, Path], keep_pixels: set) -> Tuple[List[str], np.ndarray]:
    df = pd.read_csv(embedding_tsv, sep="\t")
    id_col = df.columns[0]
    pixels: List[str] = []
    vecs: List[np.ndarray] = []
    for _, row in df.iterrows():
        px = norm_pixel_name(row[id_col])
        if px not in keep_pixels:
            continue
        v = row[df.columns[1:]].values.astype(float)
        pixels.append(px)
        vecs.append(v)
    if not pixels:
        raise ValueError("No embedding pixels matched cluster pixels.")
    return pixels, np.vstack(vecs)


def build_knn_graph(X: np.ndarray, k: int) -> np.ndarray:
    n = X.shape[0]
    k_eff = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(X)
    _, idx = nn.kneighbors(X, return_distance=True)
    if k_eff > 1:
        return idx[:, 1:]
    return idx[:, :0]


def open_text_maybe_gzip(path: Union[str, Path]) -> Iterable[str]:
    """
    Open a text file that may be gzipped. Returns an iterator of lines.
    If path == '-', read from stdin.
    """
    import sys
    p = str(path)
    if p == "-":
        return sys.stdin
    if p.endswith(".gz"):
        return gzip.open(p, "rt")
    return open(p, "rt")


def normalize_spot_ids(values: Sequence[str]) -> np.ndarray:
    """
    Normalize spot/pixel ids: strip + replace 'x' with '_'.
    """
    idx = pd.Index(values).astype(str).str.strip()
    return idx.str.replace("x", "_", regex=False).to_numpy()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified utility entrypoint.")
    sub = parser.add_subparsers(dest="command", required=True)

    tenx_counts = sub.add_parser("tenx-counts", help="Convert a 10x matrix folder to spot x gene TSV(.gz).")
    tenx_counts.add_argument("--tenx-dir", required=True, help="Folder containing matrix/features/barcodes.")
    tenx_counts.add_argument("--output-tsv", required=True, help="Output TSV path; .gz suffix enables gzip output.")
    tenx_counts.add_argument("--log-every", type=int, default=500, help="Log progress every N spots.")

    spots_used = sub.add_parser("spot-meta-10x", help="Build spots_used.tsv from 10x inputs.")
    spots_used.add_argument("--meta-tsv", required=True, help="TSV with spot/pixel and optional tumor column.")
    spots_used.add_argument("--tissue-positions-csv", required=True, help="10x tissue_positions_list.csv(.gz).")
    spots_used.add_argument("--scalefactors-json", required=True, help="10x scalefactors_json.json(.gz).")
    spots_used.add_argument("--image-scale", choices=["hires", "lowres", "fullres"], default="fullres", help="Which image scale to use.")
    spots_used.add_argument("--patho-img", default=None, help="Optional pathology image matching --image-scale; if provided, imageY is written in the flipped-y image convention.")
    spots_used.add_argument("--output-tsv", required=True, help="Output spots_used.tsv path.")
    spots_used.add_argument("--keep-outside-tissue", action="store_true", help="Keep rows where in_tissue != 1.")

    benchmark = sub.add_parser("prepare-mt-benchmark", help="Prepare benchmark-ready mt matrices and label tables.")
    benchmark.add_argument("--matrix", required=True, help="Input mt matrix TSV(.gz).")
    benchmark.add_argument("--labels", required=True, help="Input label TSV, with or without a header.")
    benchmark.add_argument("--out-matrix", required=True, help="Output subset matrix TSV(.gz).")
    benchmark.add_argument("--out-labels", required=True, help="Output cleaned labels TSV.")
    benchmark.add_argument("--out-summary", required=True, help="Output summary JSON.")
    benchmark.add_argument("--strip-cell-suffix", action="store_true", help="Normalize cell names by removing trailing '-digits'.")
    benchmark.add_argument("--drop-normalized-duplicates", action="store_true", help="Drop all cells whose normalized names are duplicated.")
    benchmark.add_argument("--keep-top-clones", type=int, default=0, help="Keep only the N largest clones after cleaning.")

    return parser


def _run_tenx_counts(args: argparse.Namespace) -> None:
    tenx_dir = Path(args.tenx_dir).resolve()
    out_tsv = Path(args.output_tsv).resolve()

    matrix_path = find_one(tenx_dir, ["matrix.mtx.gz", "matrix.mtx"])
    features_path = find_one(
        tenx_dir,
        ["features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv", "peaks.bed.gz", "peaks.bed"],
    )
    barcodes_path = find_one(tenx_dir, ["barcodes.tsv.gz", "barcodes.tsv"])

    genes = read_features(features_path)
    barcodes = read_barcodes(barcodes_path)

    mat = mmread(matrix_path).tocsc()
    n_genes, n_spots = mat.shape
    if n_genes != len(genes):
        raise ValueError(f"Feature count mismatch: matrix has {n_genes}, features has {len(genes)}")
    if n_spots != len(barcodes):
        raise ValueError(f"Barcode count mismatch: matrix has {n_spots}, barcodes has {len(barcodes)}")

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open_output(out_tsv) as out:
        out.write("spot\t" + "\t".join(genes) + "\n")
        for j, spot in enumerate(barcodes):
            col = mat.getcol(j)
            vals = np.zeros(n_genes, dtype=np.int64)
            if col.nnz > 0:
                vals[col.indices] = np.asarray(col.data).astype(np.int64, copy=False)
            out.write(spot + "\t" + "\t".join(map(str, vals.tolist())) + "\n")
            if args.log_every > 0 and (j + 1) % args.log_every == 0:
                print(f"[INFO] exported {j + 1}/{n_spots} spots")

    print(f"[INFO] wrote expression matrix: {out_tsv} (spots={n_spots}, genes={n_genes})")


def _run_spots_used_10x(args: argparse.Namespace) -> None:
    meta_tsv = Path(args.meta_tsv).resolve()
    tissue_positions_csv = Path(args.tissue_positions_csv).resolve()
    scalefactors_json = Path(args.scalefactors_json).resolve()
    output_tsv = Path(args.output_tsv).resolve()
    patho_img = None if not args.patho_img else Path(args.patho_img).resolve()

    positions = load_tissue_positions(tissue_positions_csv)
    if not args.keep_outside_tissue:
        positions = positions.loc[positions["in_tissue"] == 1].copy()
    if positions.empty:
        raise ValueError("No positions left after in_tissue filtering.")

    scale_factors = load_scalefactors(scalefactors_json)
    if args.image_scale == "hires":
        scale = float(scale_factors["tissue_hires_scalef"])
    elif args.image_scale == "lowres":
        scale = float(scale_factors["tissue_lowres_scalef"])
    else:
        scale = 1.0

    image_height = None
    if patho_img is not None:
        from PIL import Image

        with Image.open(patho_img) as im:
            image_height = float(im.size[1])

    meta_df = load_meta(meta_tsv)
    ordered = meta_df.merge(
        positions,
        left_on="spot",
        right_on="barcode",
        how="inner",
    )
    if ordered.empty:
        raise ValueError("No overlapping barcodes between metadata and tissue positions.")

    out = pd.DataFrame(
        {
            "spot": ordered["barcode"].astype(str).str.strip(),
            "X": ordered["array_row"].astype(int),
            "Y": ordered["array_col"].astype(int),
            "imageX": ordered["pxl_col"].astype(float) * scale,
            "imageY": (
                (image_height - 1.0) - (ordered["pxl_row"].astype(float) * scale)
                if image_height is not None
                else ordered["pxl_row"].astype(float) * scale
            ),
        }
    )
    if "tumor" in ordered:
        out["tumor"] = ordered["tumor"].astype(float)

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_tsv, sep="\t", index=False)
    print(f"[INFO] wrote spots_used: {output_tsv} (rows={out.shape[0]})")


def _run_prepare_mt_benchmark(args: argparse.Namespace) -> None:
    matrix_path = Path(args.matrix).expanduser().resolve()
    labels_path = Path(args.labels).expanduser().resolve()
    out_matrix_path = Path(args.out_matrix).expanduser().resolve()
    out_labels_path = Path(args.out_labels).expanduser().resolve()
    out_summary_path = Path(args.out_summary).expanduser().resolve()

    out_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    out_labels_path.parent.mkdir(parents=True, exist_ok=True)
    out_summary_path.parent.mkdir(parents=True, exist_ok=True)

    labels = load_labels(labels_path)
    labels["spot"] = labels["spot"].astype(str).map(lambda x: normalize_name(x, bool(args.strip_cell_suffix)))
    labels["label"] = labels["label"].astype(str)

    raw_label_count = int(labels.shape[0])
    duplicate_groups = int(labels.loc[labels["spot"].duplicated(keep=False), "spot"].nunique())
    if args.drop_normalized_duplicates:
        labels = labels.loc[~labels["spot"].duplicated(keep=False)].copy()
    else:
        labels = labels.drop_duplicates("spot", keep="first").copy()

    if int(args.keep_top_clones) > 0:
        keep_labels = labels["label"].value_counts().head(int(args.keep_top_clones)).index.tolist()
        labels = labels.loc[labels["label"].isin(keep_labels)].copy()

    labels = labels.sort_values(["label", "spot"]).reset_index(drop=True)
    labels.to_csv(out_labels_path, sep="\t", index=False)

    matrix_stats = write_subset_matrix(
        input_path=matrix_path,
        output_path=out_matrix_path,
        keep_norm_spots=labels["spot"].astype(str).tolist(),
        strip_cell_suffix=bool(args.strip_cell_suffix),
        drop_normalized_duplicates=bool(args.drop_normalized_duplicates),
    )

    summary = {
        "matrix": str(matrix_path),
        "labels": str(labels_path),
        "out_matrix": str(out_matrix_path),
        "out_labels": str(out_labels_path),
        "strip_cell_suffix": bool(args.strip_cell_suffix),
        "drop_normalized_duplicates": bool(args.drop_normalized_duplicates),
        "keep_top_clones": int(args.keep_top_clones),
        "label_input_rows": int(raw_label_count),
        "label_duplicate_normalized_groups": int(duplicate_groups),
        "label_output_rows": int(labels.shape[0]),
        "label_output_clone_counts": {
            str(k): int(v) for k, v in labels["label"].value_counts().sort_index().to_dict().items()
        },
    }
    summary.update(matrix_stats)

    with open(out_summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"out_matrix\t{out_matrix_path}")
    print(f"out_labels\t{out_labels_path}")
    print(f"out_summary\t{out_summary_path}")
    print(f"label_output_rows\t{summary['label_output_rows']}")
    print(f"matrix_output_cells\t{summary['matrix_output_cells']}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "tenx-counts":
        _run_tenx_counts(args)
        return
    if args.command == "spot-meta-10x":
        _run_spots_used_10x(args)
        return
    if args.command == "prepare-mt-benchmark":
        _run_prepare_mt_benchmark(args)
        return
    raise SystemExit(f"Unknown utils command: {args.command}")


if __name__ == "__main__":
    main()
