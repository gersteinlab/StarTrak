#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from libexec.mm_scope import validate_rank_scope


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw train top variants with drawVAR6panel.py."
    )
    parser.add_argument("--qc-candidates-tsv", required=True)
    parser.add_argument("--normal-matrix", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--draw-script", required=True)
    parser.add_argument("--spot-meta-tsv", default=None)
    parser.add_argument("--patho-img", default=None)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--label", default="spatialdiff")
    parser.add_argument("--source", choices=["normal", "mm", "all"], default="all")
    parser.add_argument("--mm-ranking", choices=("exclude", "separate", "joint"), default=None)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_float(value: object) -> float:
    try:
        out = float(str(value))
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def open_text(path: str | Path):
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def safe_file_token(value: str) -> str:
    out = []
    for char in str(value).strip():
        if char.isalnum() or char in "._-":
            out.append(char)
        else:
            out.append("_")
    token = "".join(out).strip("_")
    return token or "variant"


def matrix_variant_id(value: str) -> str:
    text = str(value).strip()
    return text[3:] if text.startswith("mm_") else text


def load_qc_manifest_top_rows(path: Path, label: str, top_n: int, source: str,
                              mm_ranking: str | None = None) -> list[dict[str, str]]:
    label_text = str(label).strip().lower()
    rank_col = "rank_vafrank" if label_text in {"vafdiff", "vafrank"} else "rank_spatial"
    source_text = str(source).strip().lower()
    rows: list[dict[str, str]] = []
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"variant_id", "status", rank_col}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"QC candidate manifest missing columns for {label}: {sorted(missing)}")
        manifest = list(reader)
        if mm_ranking is not None:
            validate_rank_scope(manifest, mm_ranking, path)
        for row in manifest:
            if str(row.get("status", "")).strip().upper() != "PASS":
                continue
            rank = parse_float(row.get(rank_col))
            if not math.isfinite(rank):
                continue
            variant = str(row.get("variant_id", "")).strip()
            if not variant:
                continue
            is_mm = variant.startswith("mm_")
            if mm_ranking == "exclude" and is_mm:
                continue
            if source_text == "mm" and not is_mm:
                continue
            if source_text == "normal" and is_mm:
                continue
            row["variant"] = variant
            row["metric_rank"] = str(int(rank))
            rows.append(row)
    rows.sort(key=lambda row: (int(row["metric_rank"]), row["variant"]))
    return rows[: max(0, int(top_n))]


def draw_variant_batch(
    *,
    args: argparse.Namespace,
    rows: list[dict[str, str]],
    matrix_path: Path,
    out_dir: Path,
) -> int:
    if not rows:
        return 0
    temp_dir = out_dir / ".drawVAR6panel_batch"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    variants = [matrix_variant_id(str(row["variant"]).strip()) for row in rows]

    cmd = [
        sys.executable,
        str(Path(args.draw_script)),
        "--variant-input",
        ",".join(variants),
        "--variation-matrix",
        str(matrix_path),
        "--out-dir",
        str(temp_dir),
        "--dpi",
        str(int(args.dpi)),
        "--rank-start",
        "1",
    ]
    if args.spot_meta_tsv:
        cmd.extend(["--spot-meta-tsv", str(args.spot_meta_tsv)])
    if args.patho_img:
        cmd.extend(["--patho-img", str(args.patho_img)])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout or "").strip().splitlines()
        failure = message[-1] if message else f"drawVAR6panel.py exited with {proc.returncode}"
        for row in rows:
            row["status"] = "failed"
            row["png"] = failure
        shutil.rmtree(temp_dir, ignore_errors=True)
        return 0
    drawn = 0
    for rank, row in enumerate(rows, start=1):
        name_prefix = f"rank{rank:03d}_"
        matches = sorted(temp_dir.glob(f"{name_prefix}*.png"))
        if not matches:
            row["status"] = "missing_output"
            row["png"] = ""
            continue
        variant = str(row["variant"]).strip()
        final_png = out_dir / f"{name_prefix}{safe_file_token(variant)}.png"
        if final_png.exists():
            final_png.unlink()
        shutil.move(str(matches[0]), str(final_png))
        row["status"] = "drawn"
        row["png"] = str(final_png)
        drawn += 1
    shutil.rmtree(temp_dir, ignore_errors=True)
    return drawn


def main() -> int:
    args = parse_args()
    normal_matrix = Path(args.normal_matrix).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_qc_manifest_top_rows(
        Path(args.qc_candidates_tsv).expanduser().resolve(),
        str(args.label),
        int(args.top_n),
        str(args.source),
        args.mm_ranking,
    )

    label = safe_file_token(str(args.label).strip().lower() or "spatialdiff")
    if args.dry_run:
        print(f"[INFO] dry-run {label} panels selected={len(rows)}", file=sys.stderr)
        return 0
    drawn = draw_variant_batch(args=args, rows=rows, matrix_path=normal_matrix, out_dir=out_dir)

    if drawn == 0 and rows:
        raise SystemExit(f"No {label} panels were drawn.")
    print(f"[INFO] {label} panels drawn={drawn}/{len(rows)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
