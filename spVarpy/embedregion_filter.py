from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import pandas as pd

from .utils import open_text_maybe_gzip


EMBEDREGION_PIXEL_RE = re.compile(r"^\d+[_x]\d+$")
EMBEDREGION_KEY_CANDIDATES = ("spot", "pixel", "cell", "barcode", "sample")


def normalize_embedregion_cell_name(value: object) -> str:
    return str(value).strip().replace("x", "_")


def _detect_delimiter(line: str) -> Optional[str]:
    if "\t" in line:
        return "\t"
    if "," in line:
        return ","
    return None


def _dedup_keep_order(values: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for value in values:
        key = normalize_embedregion_cell_name(value)
        if key == "" or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def load_embedregion_cells(path: str) -> List[str]:
    region_path = Path(path).expanduser().resolve()
    with open_text_maybe_gzip(str(region_path)) as handle:
        raw_lines = [line.rstrip("\n\r") for line in handle if line.strip() != ""]
    if not raw_lines:
        raise ValueError(f"embedregion file is empty: {region_path}")
    delim = _detect_delimiter(raw_lines[0])
    if delim is None:
        first = raw_lines[0].strip().lower()
        values = [line.strip() for line in raw_lines[1 if first in EMBEDREGION_KEY_CANDIDATES else 0 :]]
        out = _dedup_keep_order(values)
        if not out:
            raise ValueError(f"embedregion file does not contain any usable cell ids: {region_path}")
        return out
    header = [x.strip().lower() for x in raw_lines[0].split(delim)]
    key_idx = next((i for i, name in enumerate(header) if name in EMBEDREGION_KEY_CANDIDATES), 0)
    values = [
        parts[key_idx].strip()
        for parts in (line.split(delim) for line in raw_lines[1 if any(name in EMBEDREGION_KEY_CANDIDATES for name in header) else 0 :])
        if key_idx < len(parts)
    ]
    out = _dedup_keep_order(values)
    if not out:
        raise ValueError(f"embedregion file does not contain any usable cell ids: {region_path}")
    return out


def filter_embedding_tsv(*, input_path: str, output_path: str, keep_cells: Sequence[str]) -> Dict[str, object]:
    df = pd.read_csv(input_path, sep="\t", low_memory=False)
    key_col = str(df.columns[0])
    df["_norm_cell"] = df[key_col].astype(str).map(normalize_embedregion_cell_name)
    dedup = df.loc[~df["_norm_cell"].duplicated(keep="first")].copy()
    keep_order = [cell for cell in keep_cells if cell in set(dedup["_norm_cell"].tolist())]
    if not keep_order:
        raise ValueError(f"No overlapping embedregion cells in embedding TSV: {input_path}")
    out_df = dedup.set_index("_norm_cell", drop=False).loc[keep_order].reset_index(drop=True).drop(columns=["_norm_cell"])
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)
    return {
        "input": str(Path(input_path).expanduser().resolve()),
        "output": str(out_path),
        "n_rows_input": int(df.shape[0]),
        "n_rows_output": int(out_df.shape[0]),
    }


def filter_meta_tsv(*, input_path: str, output_path: str, keep_cells: Sequence[str]) -> Dict[str, object]:
    df = pd.read_csv(input_path, sep="\t", low_memory=False, dtype=str)
    key_col = next((c for c in df.columns if str(c).strip().lower() in {"spot", "pixel"}), str(df.columns[0]))
    df["_norm_cell"] = df[key_col].astype(str).map(normalize_embedregion_cell_name)
    dedup = df.loc[~df["_norm_cell"].duplicated(keep="first")].copy()
    keep_order = [cell for cell in keep_cells if cell in set(dedup["_norm_cell"].tolist())]
    if not keep_order:
        raise ValueError(f"No overlapping embedregion cells in meta TSV: {input_path}")
    out_df = dedup.set_index("_norm_cell", drop=False).loc[keep_order].reset_index(drop=True).drop(columns=["_norm_cell"])
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)
    return {
        "input": str(Path(input_path).expanduser().resolve()),
        "output": str(out_path),
        "n_rows_input": int(df.shape[0]),
        "n_rows_output": int(out_df.shape[0]),
        "key_col": str(key_col),
    }


def filter_var_matrix_tsv(*, input_path: str, output_path: str, keep_cells: Sequence[str]) -> Dict[str, object]:
    input_resolved = str(Path(input_path).expanduser().resolve())
    if Path(input_resolved) == Path(output_path).expanduser().resolve():
        raise ValueError("embedregion requires an output path different from the source matrix")
    with open_text_maybe_gzip(input_resolved) as handle:
        header = next(iter(handle)).rstrip("\n").split("\t")
        header_lower = [str(x).strip().lower() for x in header]
        summary_col = header_lower.index("summaryratio") if "summaryratio" in header_lower else None
        if "summaryratio" in header_lower:
            pstart = header_lower.index("summaryratio") + 1
        elif "variation" in header_lower:
            pstart = header_lower.index("variation") + 1
        else:
            pstart = next(
                (i for i, value in enumerate(header) if EMBEDREGION_PIXEL_RE.match(normalize_embedregion_cell_name(value))),
                1,
            )
        if pstart >= len(header):
            raise ValueError(f"Matrix has no spot columns: {input_path}")
        header_spots = [normalize_embedregion_cell_name(x) for x in header[pstart:]]
        header_lookup = {spot: pstart + i for i, spot in enumerate(header_spots)}
        keep_order = [cell for cell in keep_cells if cell in header_lookup]
        if not keep_order:
            raise ValueError(f"No overlapping embedregion cells in var matrix: {input_path}")
        keep_cols = [header_lookup[cell] for cell in keep_order]
        out_path = Path(output_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        open_fn = gzip.open if str(out_path).endswith(".gz") else open
        compression = {"compresslevel": 1} if str(out_path).endswith(".gz") else {}
        row_count = 0
        with open_fn(out_path, "wt", encoding="utf-8", **compression) as out_handle:
            out_handle.write("\t".join(header[:pstart] + [header[idx] for idx in keep_cols]) + "\n")
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < len(header):
                    parts.extend([""] * (len(header) - len(parts)))
                values = [parts[idx] for idx in keep_cols]
                prefix = parts[:pstart]
                if summary_col is not None:
                    alt = depth = 0
                    for value in values:
                        if value and "/" in value:
                            a, d = value.split("/", 1)
                            alt += int(a)
                            depth += int(d)
                    prefix[summary_col] = f"{alt}/{depth}"
                out_handle.write("\t".join(prefix + values) + "\n")
                row_count += 1
    return {
        "input": input_resolved,
        "output": str(out_path),
        "n_cells_input": int(len(header_spots)),
        "n_cells_output": int(len(keep_order)),
        "n_rows_output": int(row_count),
    }


def filter_expression_tsv(*, input_path: str, output_path: str, keep_cells: Sequence[str]) -> Dict[str, object]:
    """Stream wide (either orientation) or obs/var/value expression TSVs."""
    keep = set(keep_cells)
    out_path = Path(output_path).expanduser().resolve()
    if out_path == Path(input_path).expanduser().resolve():
        raise ValueError("embedregion requires an output path different from the source expression")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    open_fn = gzip.open if str(out_path).endswith(".gz") else open
    compression = {"compresslevel": 1} if str(out_path).endswith(".gz") else {}
    seen = set()
    retained = set()
    with open_text_maybe_gzip(input_path) as source:
        header = next(iter(source)).rstrip("\n\r").split("\t")
        columns = [i for i, cell in enumerate(header[1:], 1) if normalize_embedregion_cell_name(cell) in keep]
        gene_header = header[0].strip().lower() in {"gene", "genes", "feature", "features", "gene_id", "geneid", "symbol", "gene_name"}
        by_column = bool(columns) or gene_header
        if by_column and not columns:
            raise ValueError(f"No overlapping embedregion cells in expression TSV: {input_path}")
        with open_fn(out_path, "wt", encoding="utf-8", **compression) as output:
            output.write("\t".join([header[0]] + [header[i] for i in columns]) + "\n" if by_column else "\t".join(header) + "\n")
            for line in source:
                if by_column:
                    fields = line.rstrip("\n\r").split("\t")
                    output.write("\t".join([fields[0]] + [fields[i] for i in columns]) + "\n")
                else:
                    cell = normalize_embedregion_cell_name(line.split("\t", 1)[0])
                    seen.add(cell)
                    if cell in keep:
                        output.write(line)
                        retained.add(cell)
    if by_column:
        seen = set(map(normalize_embedregion_cell_name, header[1:]))
        retained = {normalize_embedregion_cell_name(header[i]) for i in columns}
    if not retained:
        raise ValueError(f"No overlapping embedregion cells in expression TSV: {input_path}")
    return {"input": str(Path(input_path).resolve()), "output": str(out_path),
            "n_cells_input": len(seen), "n_cells_output": len(retained)}
