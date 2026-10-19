#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply an embedregion keep-list to pipeline intermediates.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--embedregion", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--embedding-in", default="")
    parser.add_argument("--embedding-out", default="")
    parser.add_argument("--varmat-in", default="")
    parser.add_argument("--varmat-out", default="")
    parser.add_argument("--mm-varmat-in", default="")
    parser.add_argument("--mm-varmat-out", default="")
    parser.add_argument("--expression-in", default="")
    parser.add_argument("--expression-out", default="")
    parser.add_argument("--spot-meta-in", default="")
    parser.add_argument("--spot-meta-out", default="")
    parser.add_argument("--label-meta-in", default="")
    parser.add_argument("--label-meta-out", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).expanduser().resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from spVarpy.embedregion_filter import (  # noqa: WPS433
        filter_embedding_tsv,
        filter_expression_tsv,
        filter_meta_tsv,
        filter_var_matrix_tsv,
        load_embedregion_cells,
    )

    keep_cells = load_embedregion_cells(args.embedregion)
    summary = {
        "embedregion": str(Path(args.embedregion).expanduser().resolve()),
        "n_cells_requested": int(len(keep_cells)),
        "outputs": {},
    }

    if args.embedding_in and args.embedding_out:
        summary["outputs"]["embedding"] = filter_embedding_tsv(
            input_path=args.embedding_in,
            output_path=args.embedding_out,
            keep_cells=keep_cells,
        )
    if args.varmat_in and args.varmat_out:
        print("[INFO] Filter variant matrix to embedregion cells", flush=True)
        summary["outputs"]["var_matrix"] = filter_var_matrix_tsv(
            input_path=args.varmat_in,
            output_path=args.varmat_out,
            keep_cells=keep_cells,
        )
    if args.mm_varmat_in and args.mm_varmat_out:
        summary["outputs"]["mm_var_matrix"] = filter_var_matrix_tsv(
            input_path=args.mm_varmat_in, output_path=args.mm_varmat_out, keep_cells=keep_cells,
        )
    if args.expression_in and args.expression_out:
        summary["outputs"]["expression"] = filter_expression_tsv(
            input_path=args.expression_in, output_path=args.expression_out, keep_cells=keep_cells,
        )
    if args.spot_meta_in and args.spot_meta_out:
        summary["outputs"]["spot_meta"] = filter_meta_tsv(
            input_path=args.spot_meta_in,
            output_path=args.spot_meta_out,
            keep_cells=keep_cells,
        )
    if args.label_meta_in and args.label_meta_out:
        summary["outputs"]["label_meta"] = filter_meta_tsv(
            input_path=args.label_meta_in,
            output_path=args.label_meta_out,
            keep_cells=keep_cells,
        )
    if args.summary_json:
        out_path = Path(args.summary_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
    print("[INFO] embedregion: " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
