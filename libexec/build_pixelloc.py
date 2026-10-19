#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a pixelloc file from spot metadata, matching BAM read-name spot style when possible."
    )
    parser.add_argument("--spot-meta-tsv", required=True)
    parser.add_argument("--output-pixelloc", required=True)
    parser.add_argument("--bam", default="")
    parser.add_argument("--samtools", default="samtools")
    parser.add_argument("--sample-size", type=int, default=5000)
    return parser.parse_args()


def open_text(path: str | Path):
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt", encoding="utf-8", errors="replace")
    return open(text, "rt", encoding="utf-8", errors="replace")


def spot_x_to_underscore(value: object) -> str:
    return str(value).strip().replace("x", "_")


def qname_to_rna_awk_spot(qname: object) -> str:
    text = str(qname).strip()
    if "|:_:|" in text:
        text = text.split("|:_:|", 1)[1]
    text = text.split(":", 1)[0]
    if "_" in text:
        text = text.split("_", 1)[1]
    return text


def sample_bam_spots(bam_path: str, samtools: str, sample_size: int) -> list[str]:
    if not bam_path or not os.path.exists(bam_path):
        return []
    try:
        proc = subprocess.Popen(
            [samtools, "view", "-@", "1", bam_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return []

    spots: list[str] = []
    stopped_early = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            fields = line.rstrip("\n").split("\t", 1)
            if not fields or not fields[0]:
                continue
            spot = qname_to_rna_awk_spot(fields[0])
            if spot:
                spots.append(spot)
            if len(spots) >= sample_size:
                stopped_early = True
                break
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if stopped_early:
            proc.kill()
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
            proc.wait()
    return spots


def load_spot_meta_first_column(path: str | Path) -> list[str]:
    spots: list[str] = []
    with open_text(path) as handle:
        next(handle, None)
        for line in handle:
            fields = line.rstrip("\n").split("\t", 1)
            if fields and fields[0].strip():
                spots.append(fields[0].strip())
    return spots


def main() -> int:
    args = parse_args()
    spots = load_spot_meta_first_column(args.spot_meta_tsv)
    raw_set = set(spots)
    underscore_spots = [spot_x_to_underscore(spot) for spot in spots]
    underscore_set = set(underscore_spots)

    sampled_spots = sample_bam_spots(args.bam, args.samtools, int(args.sample_size))
    sampled_set = set(sampled_spots)
    raw_hits = len(sampled_set & raw_set)
    underscore_hits = len(sampled_set & underscore_set)
    use_underscore = bool(
        sampled_set
        and underscore_hits > raw_hits
        and underscore_hits >= max(3, raw_hits * 2)
    )
    out_spots = underscore_spots if use_underscore else spots

    output_path = Path(args.output_pixelloc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for spot in out_spots:
            handle.write(f"{spot}\n")

    style = "x_to_underscore" if use_underscore else "raw"
    print(
        "[INFO] pixelloc spot style="
        f"{style}; bam_sampled_spots={len(sampled_spots)} raw_hits={raw_hits} "
        f"x_to_underscore_hits={underscore_hits}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
