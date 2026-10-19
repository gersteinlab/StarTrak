#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def _lines(text: str) -> List[str]:
    return text.splitlines(keepends=True)


def _md_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _quote(value: str) -> str:
    return json.dumps(str(value))


def _metadata_has_spatial_coords(meta_tsv: Path) -> bool:
    opener = gzip.open if str(meta_tsv).endswith(".gz") else open
    with opener(meta_tsv, "rt", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
    cols = {col.strip().lower() for col in header}
    return (
        ({"imagex", "imagey"} <= cols)
        or ({"x_pixel", "y_pixel"} <= cols)
        or ({"x", "y"} <= cols)
    )


def _write_notebook(path: Path, notebook: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=2, ensure_ascii=False)


def _run_cmd(cmd: Sequence[str], cwd: Path) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        return int(proc.returncode), str(proc.stdout)
    except Exception as exc:  # pragma: no cover - best effort
        return 127, f"{type(exc).__name__}: {exc}"


def _execute_notebook_once(nb_path: Path, *, timeout_s: int, log_name: str) -> Tuple[bool, Path]:
    log_path = nb_path.parent / log_name
    timeout_arg = f"--ExecutePreprocessor.timeout={int(timeout_s)}"
    cmds: List[Tuple[str, List[str]]] = [
        (
            "python -m jupyter nbconvert",
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                timeout_arg,
                str(nb_path),
            ],
        )
    ]

    if shutil.which("jupyter"):
        cmds.append(
            (
                "jupyter nbconvert",
                [
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "notebook",
                    "--execute",
                    "--inplace",
                    timeout_arg,
                    str(nb_path),
                ],
            )
        )
    with open(log_path, "w", encoding="utf-8") as logf:
        for title, cmd in cmds:
            logf.write(f"[CMD] {title}\n")
            logf.write("$ " + " ".join(cmd) + "\n")
            code, out = _run_cmd(cmd, cwd=nb_path.parent)
            logf.write(out)
            logf.write("\n")
            if code == 0:
                logf.write("[OK] Notebook executed successfully.\n")
                return True, log_path
        logf.write("[FAIL] All notebook execution attempts failed.\n")
        return False, log_path


def _check_predict_notebook_prerequisites(
    *,
    predict_tree: Path,
    spot_meta_tsv: Path | None,
    patho_img: Path | None,
) -> Tuple[bool, str]:
    if not predict_tree.exists():
        return False, f"missing predict tree: {predict_tree}"
    if spot_meta_tsv is None:
        return False, "spot_meta TSV is required for predict notebooks."
    if not spot_meta_tsv.exists():
        return False, f"missing spot_meta TSV: {spot_meta_tsv}"
    if not _metadata_has_spatial_coords(spot_meta_tsv):
        return False, "spot_meta TSV has no spatial coordinate columns."
    if patho_img is not None and not patho_img.exists():
        return False, f"missing pathology image: {patho_img}"
    return True, "ok"


def _build_predict_notebook(
    *,
    repo_root: Path,
    output_dir: Path,
    sample_id: str,
    tree_path: Path,
    spot_meta_tsv: Path,
    patho_img: Path | None,
) -> Dict[str, Any]:
    repo_root_s = _quote(str(repo_root))
    output_dir_s = _quote(str(output_dir))
    sample_id_s = _quote(str(sample_id))
    tree_path_s = _quote(str(tree_path))
    spot_meta_s = _quote(str(spot_meta_tsv))
    patho_img_s = "None" if patho_img is None else f"Path({_quote(str(patho_img))})"

    cells: List[Dict[str, Any]] = [
        _md_cell(
            "# Predict Spatial Tree Result\n"
            "Auto-generated from predict-stage outputs.\n"
            "This notebook reads the existing predict `*.nwk`, `spot_meta.tsv`, and optional pathology image. "
            "Plots are embedded in this notebook; no PNG or clone-table copies are written. "
            "Edit the parameter cell and rerun cells to adjust the clone cut, colors, and point size.\n"
        ),
        _code_cell(
            f"""import sys
from pathlib import Path

REPO_ROOT = Path({repo_root_s})
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spVarpy.allEvtree import (
    _newick_text_to_tree,
    load_spatial_layout,
    render_tree_png,
)
from spVarpy.utils import load_rgb_image as _load_rgb_image
from spVarpy.tree_clone import (
    discover_variant_matrix_paths,
    run_tree_clone_clustering as load_spatialtree,
)
"""
        ),
        _code_cell(
            f"""SAMPLE_ID = {sample_id_s}
OUTPUT_DIR = Path({output_dir_s})
TREE_PATH = Path({tree_path_s})
SPOT_META = Path({spot_meta_s})
PATHO_IMG = {patho_img_s}

CUT_HEIGHT = 0.20
NEW_CUT_HEIGHT = CUT_HEIGHT
MIN_CLONE_SIZE = 20
MAX_CLONES = 20
POINT_SIZE = 10.0
ALPHA = 0.90

RUN_SAMPLE_ID = f"{{SAMPLE_ID}}_predict"
VARIANT_MATRIX_PATHS = discover_variant_matrix_paths(OUTPUT_DIR, sample_id=SAMPLE_ID)

print("tree_path:", TREE_PATH)
print("spot_meta:", SPOT_META)
print("patho_img:", PATHO_IMG)
print("variant_matrix_paths:", VARIANT_MATRIX_PATHS)
"""
        ),
        _code_cell(
            """tree = _newick_text_to_tree(TREE_PATH.read_text())
ordered_spots = tree.leaf_names.astype(str).tolist()
x_pixel, y_pixel, coord_cols = load_spatial_layout(SPOT_META, ordered_spots)

image_rgb = None
if PATHO_IMG is not None and PATHO_IMG.exists():
    image_rgb = _load_rgb_image(str(PATHO_IMG))

if image_rgb is not None and tuple(coord_cols) in {("x_pixel", "y_pixel"), ("imageX", "imageY")}:
    y_plot = float(image_rgb.shape[0]) - 1.0 - y_pixel
else:
    y_plot = y_pixel

spatialtree = load_spatialtree(
    embedding=None,
    tree=tree,
    spot_names=ordered_spots,
    x=x_pixel,
    y=y_plot,
    image=image_rgb,
    sample_id=RUN_SAMPLE_ID,
    top_n=int(MAX_CLONES),
    min_clone_size=int(MIN_CLONE_SIZE),
    cut_height=float(CUT_HEIGHT),
    variant_matrix_path=VARIANT_MATRIX_PATHS,
    point_size=float(POINT_SIZE),
    alpha=float(ALPHA),
)
spatialtree = render_tree_png(
    spatialtree,
    run_sample_id=RUN_SAMPLE_ID,
)
"""
        ),
        _md_cell("# update cut / colors\n"),
        _code_cell(
            """# Edit NEW_CUT_HEIGHT, POINT_SIZE, ALPHA, clone_color, or select_clone, then rerun this cell.
# Examples:
# spatialtree = render_tree_png(
#     spatialtree.update_cut(cut_height=0.12),
#     run_sample_id=RUN_SAMPLE_ID,
#     point_size=14,
#     alpha=0.65,
# )
#
# Highlight one variant: clone_1 is the enriched monophyletic clade, clone_2 is
# its sister clade, clone_3 is the sister of clone_1+clone_2, and so on.
# The highlighted clade is displayed at the far left of the tree.
# spatialtree = render_tree_png(
#     spatialtree.update_cut(highlight="chr1:100:A:T"),
#     run_sample_id=RUN_SAMPLE_ID,
#     point_size=float(POINT_SIZE),
#     alpha=float(ALPHA),
# )
#
# spatialtree = render_tree_png(
#     spatialtree.update_cut(cut_depth_plan="0.4:1-0.25,2-0.25:2-0.22", select_clone="1:2:3,4"),
#     run_sample_id=RUN_SAMPLE_ID,
#     removeunassigned=True,
#     fillinstrips=True,
#     clone_color="#5084C2,#EB545C,#38498C",
# )

spatialtree = render_tree_png(
    spatialtree.update_cut(cut_height=float(NEW_CUT_HEIGHT)),
    run_sample_id=RUN_SAMPLE_ID,
    point_size=float(POINT_SIZE),
    alpha=float(ALPHA),
)
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and execute predict notebooks from existing NWK files.")
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="Build and execute a predict-stage tree notebook.")
    predict.add_argument("--output-dir", required=True, help="predict output directory.")
    predict.add_argument("--sample-id", required=True, help="Sample ID used in notebook headings.")
    predict.add_argument("--predict-tree", required=True, help="Path to the predict-stage NWK.")
    predict.add_argument("--spot-meta-tsv", required=True, help="Spot meta TSV used for spatial plotting.")
    predict.add_argument("--patho-img", default=None, help="Optional pathology image used for overlays.")
    predict.add_argument("--timeout", type=int, default=1800, help="Notebook execution timeout (seconds).")

    return parser


def _run_predict(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    predict_tree = Path(args.predict_tree).expanduser().resolve()
    spot_meta_tsv = Path(args.spot_meta_tsv).expanduser().resolve()
    patho_img = None if args.patho_img is None or str(args.patho_img).strip() == "" else Path(args.patho_img).expanduser().resolve()

    ok_to_build, detail = _check_predict_notebook_prerequisites(
        predict_tree=predict_tree,
        spot_meta_tsv=spot_meta_tsv,
        patho_img=patho_img,
    )
    if not ok_to_build:
        if detail == "spot_meta TSV has no spatial coordinate columns.":
            print(f"[INFO] Skip predict notebook: {detail}")
            return
        raise SystemExit(f"[ERROR] Cannot build predict notebook: {detail}")
    nb_path = output_dir / f"{args.sample_id}_predict_result.ipynb"
    notebook = _build_predict_notebook(
        repo_root=repo_root,
        output_dir=output_dir,
        sample_id=str(args.sample_id),
        tree_path=predict_tree,
        spot_meta_tsv=spot_meta_tsv,
        patho_img=patho_img,
    )
    _write_notebook(nb_path, notebook)
    print(f"[INFO] Generated notebook: {nb_path}")

    ok, log_path = _execute_notebook_once(
        nb_path,
        timeout_s=int(args.timeout),
        log_name=f"{nb_path.stem}.execute.log",
    )
    if ok:
        print(f"[INFO] Notebook executed once. Log: {log_path}")
    else:
        raise SystemExit(f"[ERROR] Notebook execution failed. See log: {log_path}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "predict":
        _run_predict(args)
        return
    raise SystemExit(f"Unknown notebook command: {args.command}")


if __name__ == "__main__":
    main()
