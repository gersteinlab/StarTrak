#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import math
from pathlib import Path
from typing import TextIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add explicit varanno source flags to an AF/RNA-edit annotated VCF."
    )
    parser.add_argument("--input-vcf", required=True)
    parser.add_argument("--output-vcf", required=True)
    parser.add_argument("--af-threshold", type=float, default=0.001)
    return parser.parse_args()


def open_text(path: str | Path) -> TextIO:
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def format_threshold_token(value: float) -> str:
    text = f"{float(value):.12g}"
    return text.replace("-", "m").replace(".", "_")


def parse_info_tokens(info: str) -> list[str]:
    if info == "." or info.strip() == "":
        return []
    return [item for item in info.split(";") if item and item != "."]


def info_keys(tokens: list[str]) -> set[str]:
    return {item.split("=", 1)[0] for item in tokens if item}


def parse_af_values(tokens: list[str]) -> list[float]:
    values: list[float] = []
    for item in tokens:
        key, sep, raw_value = item.partition("=")
        if key != "AF" or sep == "":
            continue
        for part in raw_value.split(","):
            try:
                value = float(part)
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
    return values


def append_flag(tokens: list[str], keys: set[str], flag: str) -> None:
    if flag in keys:
        return
    tokens.append(flag)
    keys.add(flag)


def main() -> int:
    args = parse_args()
    threshold = float(args.af_threshold)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise SystemExit("--af-threshold must be a non-negative finite number")

    le_flag = f"VCF_AF_LE_{format_threshold_token(threshold)}"
    gt_flag = f"VCF_AF_GT_{format_threshold_token(threshold)}"
    meta_lines: list[str] = []
    chrom_line = ""
    body_lines: list[str] = []
    header_info_ids: set[str] = set()

    with open_text(args.input_vcf) as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith("##"):
                meta_lines.append(line)
                if line.startswith("##INFO=<ID="):
                    header_info_ids.add(line.split("##INFO=<ID=", 1)[1].split(",", 1)[0])
                continue
            if line.startswith("#CHROM"):
                chrom_line = line
                continue
            body_lines.append(line)

    if not chrom_line:
        raise SystemExit(f"Missing #CHROM header in {args.input_vcf}")

    extra_headers = [
        (
            "IN_VCF",
            "Flag",
            "Site is present in the population VCF annotation source used by varanno.",
        ),
        (
            le_flag,
            "Flag",
            f"Population VCF AF is <= {threshold:.12g}.",
        ),
        (
            gt_flag,
            "Flag",
            f"Population VCF AF is > {threshold:.12g}.",
        ),
        (
            "IN_RNAEDIT",
            "Flag",
            "Site is present in the RNA-editing annotation source used by varanno.",
        ),
    ]

    out_path = Path(args.output_vcf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out_handle:
        for line in meta_lines:
            out_handle.write(line + "\n")
        for info_id, info_type, description in extra_headers:
            if info_id not in header_info_ids:
                out_handle.write(
                    f'##INFO=<ID={info_id},Number=0,Type={info_type},Description="{description}">\n'
                )
        out_handle.write(chrom_line + "\n")

        for line in body_lines:
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) < 8:
                out_handle.write(line + "\n")
                continue
            tokens = parse_info_tokens(fields[7])
            keys = info_keys(tokens)
            af_values = parse_af_values(tokens)

            if "AF" in keys:
                append_flag(tokens, keys, "IN_VCF")
                if any(value <= threshold for value in af_values):
                    append_flag(tokens, keys, le_flag)
                if any(value > threshold for value in af_values):
                    append_flag(tokens, keys, gt_flag)

            if "IN_REDI" in keys or "IN_RNAEDIT" in keys:
                append_flag(tokens, keys, "IN_RNAEDIT")

            fields[7] = ";".join(tokens) if tokens else "."
            out_handle.write("\t".join(fields) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
