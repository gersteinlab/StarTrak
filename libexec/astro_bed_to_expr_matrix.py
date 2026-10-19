#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate ASTRO expmat.bed(.gz) records into a spot x gene expression matrix."
    )
    parser.add_argument("--input", required=True, help="ASTRO expmat.bed(.gz).")
    parser.add_argument("--output", required=True, help="Output spot x gene TSV.gz.")
    parser.add_argument("--spot-meta-tsv", default="", help="Optional spot metadata for output row order.")
    return parser.parse_args()


def open_text(path: str | Path):
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt", encoding="utf-8")
    return open(text, "rt", encoding="utf-8")


def main() -> int:
    args = parse_args()
    counts: dict[str, dict[str, int]] = {}
    genes: set[str] = set()

    with open_text(args.input) as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            spot_id = None
            gene_names: list[str] = []
            for idx in range(0, len(fields), 8):
                x, y, gene_name, as_score, _readlen, _overlaplen, gene_len, _read_length = fields[idx : idx + 8]
                spot_id = f"{x}x{y}"
                if not gene_name:
                    continue
                if as_score != ".":
                    as_value = float(as_score)
                    gene_len_value = float(gene_len)
                    if as_value <= 25.0 and as_value <= 0.75 * gene_len_value:
                        continue
                gene_names.append(str(gene_name))

            if spot_id is None:
                continue
            unique_gene_names = sorted(set(gene_names))
            if not unique_gene_names:
                continue
            gene_id = unique_gene_names[0] if len(unique_gene_names) == 1 else "-|:".join(unique_gene_names)
            counts.setdefault(spot_id, {})
            counts[spot_id][gene_id] = counts[spot_id].get(gene_id, 0) + 1
            genes.add(gene_id)

    if not counts:
        raise SystemExit(f"[ERROR] ASTRO expression bed is empty after aggregation: {args.input}")

    spot_order: list[str] = []
    seen: set[str] = set()
    if args.spot_meta_tsv:
        with open_text(args.spot_meta_tsv) as handle:
            reader = csv.reader(handle, delimiter="\t")
            next(reader, None)
            for row in reader:
                if not row:
                    continue
                spot = str(row[0]).strip()
                if spot and spot not in seen:
                    spot_order.append(spot)
                    seen.add(spot)

    for spot in sorted(counts):
        if spot not in seen:
            spot_order.append(spot)
            seen.add(spot)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gene_order = sorted(genes)
    with gzip.open(output_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["spot", *gene_order])
        for spot in spot_order:
            row = [spot]
            gene_counts = counts.get(spot, {})
            row.extend(gene_counts.get(gene, 0) for gene in gene_order)
            writer.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
