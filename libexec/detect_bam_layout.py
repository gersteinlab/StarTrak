#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect whether a BAM appears single-end or paired-end.")
    parser.add_argument("--bam", required=True)
    parser.add_argument("--max-records", type=int, default=20000)
    parser.add_argument("--samtools", default="samtools")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    proc = subprocess.Popen(
        [args.samtools, "view", "-@", "1", args.bam],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    layout = "single"
    seen = 0
    stderr_text = ""
    stopped_early = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if seen >= int(args.max_records):
                stopped_early = True
                break
            seen += 1
            fields = line.rstrip("\n").split("\t", 3)
            if len(fields) < 2:
                continue
            try:
                flag = int(fields[1])
            except ValueError:
                continue
            if flag & 0x1:
                layout = "paired"
                stopped_early = True
                break
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            stderr_text = proc.stderr.read().strip()
        if stopped_early:
            proc.kill()
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
            proc.wait()

    if not stopped_early and proc.returncode != 0:
        raise SystemExit(stderr_text or f"samtools view failed for {args.bam}")

    print(layout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
