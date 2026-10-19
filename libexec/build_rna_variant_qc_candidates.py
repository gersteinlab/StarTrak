#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import math
import sys
from pathlib import Path

from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spVarpy import defaults
from spVarpy.variant_quality import load_variant_annotation_failures, variant_failure_reason
from libexec.mm_scope import is_mm_variant, ranking_groups, validate_rank_scope


def open_text(path: str | Path):
    text = str(path)
    return gzip.open(text, "rt") if text.endswith(".gz") else open(text, "rt")


def num(value: object) -> float:
    try:
        out = float(str(value).strip())
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def add_combined_scores(rows: list[dict[str, str]], alpha: float = 0.5) -> None:
    valid = [
        (idx, num(row.get("energy_distance")))
        for idx, row in enumerate(rows)
        if math.isfinite(num(row.get("energy_distance"))) and math.isfinite(num(row.get("energy_z_score")))
    ]
    total = len(valid)
    for rank, (idx, _) in enumerate(sorted(valid, key=lambda item: item[1], reverse=True), start=1):
        p = (total - rank + 0.5) / total
        p = min(max(p, 1e-15), 1.0 - 1e-15)
        rows[idx]["_score"] = f"{num(rows[idx].get('energy_z_score')) + alpha * float(ndtri(p)):.12g}"


def normalize_chrom(value: str) -> str:
    text = str(value).strip()
    if text.lower().startswith("chr"):
        text = text[3:]
    if text.upper() in {"M", "MT"}:
        return "MT"
    return text.upper()


def parse_variant_fields(value: str) -> tuple[str, int, str, str] | None:
    parts = str(value).strip().split(":")
    if len(parts) != 4:
        return None
    chrom, pos_text, ref, alt = parts
    try:
        pos = int(pos_text)
    except ValueError:
        return None
    if pos <= 0:
        return None
    return normalize_chrom(chrom), pos, ref.upper(), alt.upper()


def add_reason(reasons: list[str], reason: str) -> None:
    if reason and reason not in reasons:
        reasons.append(reason)


def add_variant(out: dict[str, dict[str, str]], variant: object) -> dict[str, str] | None:
    text = str(variant).strip()
    if not text:
        return None
    bare = text[3:] if text.startswith("mm_") else text
    parsed = parse_variant_fields(bare)
    key = ("mm_" if text.startswith("mm_") else "") + (
        ":".join(map(str, parsed)) if parsed is not None else bare
    )
    if key not in out:
        out[key] = {"variant": text}
    return out[key]


def prefixed_mm_variant(variant: object) -> str:
    text = str(variant).strip()
    if text.startswith("mm_"):
        return text
    return f"mm_{text}" if text else ""


def add_metric_top(
    out: dict[str, dict[str, str]],
    path: str | None,
    top_n: int,
    mm_ranking: str = "separate",
) -> None:
    if not path or not Path(path).is_file():
        return
    rows: list[dict[str, str]] = []
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"variant", "energy_z_score", "energy_distance"} <= set(reader.fieldnames or []):
            return
        for row in reader:
            variant_type = str(row.get("type", "")).strip().lower().replace("-", "_")
            z = num(row.get("energy_z_score"))
            ed = num(row.get("energy_distance"))
            if math.isfinite(z) and math.isfinite(ed):
                if variant_type in {"multimapping", "multi_mapping"}:
                    row["variant"] = prefixed_mm_variant(row.get("variant", ""))
                combined = num(row.get("combined_energy_distance_score"))
                if math.isfinite(combined):
                    row["_score"] = str(combined)
                rows.append(row)
    has_mm = any(is_mm_variant(row) for row in rows)
    for group in ranking_groups(rows, mm_ranking):
        if has_mm or any(not math.isfinite(num(row.get("_score"))) for row in group):
            add_combined_scores(group)
        group.sort(key=lambda row: (num(row["_score"]), num(row.get("energy_z_score")),
                                   num(row.get("energy_distance"))), reverse=True)
        for rank, row in enumerate(group[: max(0, top_n)], start=1):
            item = add_variant(out, row.get("variant", ""))
            if item is None:
                continue
            item["rank_spatial"] = str(rank); item["statistic_spatial"] = f"{num(row.get('_score')):.12g}"
            item["type"] = str(row.get("type", "")).strip()


def add_vafrank_top(out: dict[str, dict[str, str]], path: str | None, top_n: int,
                    mm_ranking: str = "separate") -> None:
    if not path or not Path(path).is_file():
        return
    rows: list[dict[str, str]] = []
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"variant", "vafrank_rank"} <= set(reader.fieldnames or []):
            return
        for row in reader:
            source = str(row.get("source", "")).strip().lower().replace("-", "_")
            if source in {"mm", "multimapping", "multi_mapping"}:
                row["variant"] = prefixed_mm_variant(row.get("variant", ""))
            rank = num(row.get("vafrank_rank"))
            if math.isfinite(rank):
                row["_rank"] = str(int(rank))
                rows.append(row)
    validate_rank_scope(rows, mm_ranking, path)
    if mm_ranking == "exclude":
        rows = [row for row in rows if not is_mm_variant(row)]
    rows.sort(key=lambda row: int(row["_rank"]))
    for row in rows:
        if not 1 <= int(row["_rank"]) <= int(top_n):
            continue
        item = add_variant(out, row.get("variant", ""))
        if item is None:
            continue
        item["rank_vafrank"] = str(int(row["_rank"]))
        item["statistic_embed"] = f"{num(row.get('vafrank_score')):.12g}"


def rank_value(row: dict[str, str], column: str) -> tuple[int, str]:
    value = num(row.get(column))
    if math.isfinite(value):
        return int(value), str(row.get("variant", ""))
    return 10**12, str(row.get("variant", ""))


def sorted_candidate_rows(candidates: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    rows = list(candidates.values())
    has_spatial_rank = any(str(row.get("rank_spatial", "")).strip() for row in rows)
    if has_spatial_rank:
        rows.sort(key=lambda row: (rank_value(row, "rank_spatial"), rank_value(row, "rank_vafrank")))
    else:
        rows.sort(key=lambda row: (rank_value(row, "rank_vafrank"), rank_value(row, "rank_spatial")))
    return rows


def add_control_status(rows: list[dict[str, str]], annotation_failures: dict[str, str] | None = None) -> None:
    higher_rank_positions: list[tuple[str, int]] = []
    for row in rows:
        reasons: list[str] = []
        variant = str(row.get("variant", "")).strip()
        is_mm = variant.startswith("mm_")
        bare_variant = variant[3:] if is_mm else variant
        annotation = variant_failure_reason(bare_variant, annotation_failures or {})
        for reason in annotation.split(";"):
            add_reason(reasons, reason)
        variant_type = str(row.get("type", "")).strip().lower().replace("-", "_")
        if any(token in variant_type for token in ("vcf", "snp", "rnaedit", "rna_edit")):
            add_reason(reasons, str(row.get("type", "")).strip())
        if is_mm:
            # PASS here denotes preselection only; the QC writer preserves these
            # annotation failures even though MM read-level QC is intentionally skipped.
            row["status"] = ";".join(reasons) if reasons else "PASS"
            continue
        parsed = parse_variant_fields(bare_variant)
        if parsed is not None:
            chrom, pos, ref, alt = parsed
            same_position_seen = any(
                prev_chrom == chrom and prev_pos == pos
                for prev_chrom, prev_pos in higher_rank_positions
            )
            if not same_position_seen:
                nearby_higher_rank_count = sum(
                    prev_chrom == chrom and abs(pos - prev_pos) <= 100
                    for prev_chrom, prev_pos in higher_rank_positions
                )
                if nearby_higher_rank_count >= 2:
                    add_reason(reasons, "near_variants")
            if abs(len(ref) - len(alt)) > 2:
                add_reason(reasons, "indel_edit_depth_gt_2")
            higher_rank_positions.append((chrom, pos))
        row["status"] = ";".join(reasons) if reasons else "PASS"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build top variants for RNA read-level QC.")
    parser.add_argument("--variant-metric", default=None)
    parser.add_argument("--vafrank-raw-candidates", default=None)
    parser.add_argument("--annotated-vcf", default=None)
    parser.add_argument("--top-n", type=int, default=defaults.ADMISSION_FROM_TOP_N_PER_RANKING)
    parser.add_argument("--mm-ranking", choices=("exclude", "separate", "joint"), default="separate")
    parser.add_argument("--out-tsv", required=True)
    args = parser.parse_args()

    candidates: dict[str, dict[str, str]] = {}
    add_metric_top(candidates, args.variant_metric, int(args.top_n), args.mm_ranking)
    add_vafrank_top(candidates, args.vafrank_raw_candidates, int(args.top_n), args.mm_ranking)
    rows = sorted_candidate_rows(candidates)
    if args.annotated_vcf and not Path(args.annotated_vcf).is_file():
        raise SystemExit(f"Missing annotated VCF: {args.annotated_vcf}")
    add_control_status(rows, load_variant_annotation_failures(args.annotated_vcf))

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "variant_id",
                "rank_spatial",
                "rank_vafrank",
                "status",
                "QMean",
                "diff_mismatch",
                "p_mismatches",
                "median_ALT_dist2end",
                "diff_dist2end",
                "p_dist2end",
                "statistic_spatial",
                "statistic_embed",
                "mm_ranking",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.get("variant", ""),
                    row.get("rank_spatial", ""),
                    row.get("rank_vafrank", ""),
                    row.get("status", "PASS"),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    row.get("statistic_spatial", ""),
                    row.get("statistic_embed", ""),
                    args.mm_ranking,
                ]
            )
    print(f"[INFO] wrote RNA variant QC candidates={len(rows)} to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
