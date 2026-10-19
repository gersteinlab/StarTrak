#!/usr/bin/env python3
"""Extend fixed raw rank prefixes only when qualified initialization is short."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from build_rna_variant_qc_candidates import (
    add_control_status, add_metric_top, add_vafrank_top, num, sorted_candidate_rows,
)
from spVarpy import defaults
from spVarpy.variant_quality import load_variant_annotation_failures, load_variant_quality_failures
from run_train_phyloembed_iterations import canonical_variant_key, load_solid_variant_list
from variant_quality_filter import (
    filter_rna_variant_quality, make_qc_context, write_qc_manifest_tsv, write_tsv,
)
from qc_cache import read_qc_context, write_qc_context


def load_verified_evidence(read_cache, context):
    """Changed or legacy evidence cannot short-circuit candidate QC."""
    if not read_cache.is_file():
        return {}
    with read_cache.open() as handle:
        previous = {r["variant_id"]: r for r in csv.DictReader(handle, delimiter="\t")}
    try:
        unknown = read_qc_context(read_cache, context, previous)
    except ValueError as exc:
        print(f"[INFO] Regenerate candidate-local QC for changed context: {exc}", file=sys.stderr)
        return {}
    return {k: r for k, r in previous.items() if k not in unknown}


def select_prefix(ranked, top_n, annotations, germline):
    selected = {}
    for key, original in ranked.items():
        row = dict(original)
        for col in ("rank_spatial", "rank_vafrank"):
            if not 1 <= num(row.get(col)) <= top_n:
                row.pop(col, None)
        if not any(col in row for col in ("rank_spatial", "rank_vafrank")):
            continue
        selected[key] = row
    rows = sorted_candidate_rows(selected)
    add_control_status(rows, annotations)
    for row in rows:
        if canonical_variant_key(row["variant"]) in germline:
            row["status"] = "solid_germline"
    return rows


def extend_candidates(ranked, *, top_n, spatial_min, vaf_min, annotations,
                      germline, evaluate=None, evidence=None, mm_ranking="exclude"):
    """Evaluate each distinct eligible variant once; never rerank after filtering."""
    evidence = {} if evidence is None else evidence
    step = max(1, int(top_n))
    maximum = max((int(num(r[c])) for r in ranked.values()
                   for c in ("rank_spatial", "rank_vafrank") if c in r), default=0)
    while True:
        rows = select_prefix(ranked, top_n, annotations, germline)
        pending = [r["variant"] for r in rows if r["status"] == "PASS"
                   and not r["variant"].startswith("mm_") and r["variant"] not in evidence]
        if evaluate is not None and pending:
            fresh = evaluate(pending)
            evidence.update({r["variant_id"]: r for r in fresh})
            if any(v not in evidence for v in pending):
                raise RuntimeError("QC did not return evidence for every requested candidate.")
        counts = {"rank_spatial": 0, "rank_vafrank": 0}
        for row in rows:
            variant = row["variant"]
            passed = (row["status"] == "PASS" and (evaluate is None or variant.startswith("mm_")
                      or evidence[variant]["status"] == "PASS"))
            if passed and (mm_ranking == "joint" or not variant.startswith("mm_")):
                for col in counts:
                    counts[col] += int(col in row)
        print(f"[INFO] fixed rank prefix={top_n}: eligible spatial={counts['rank_spatial']}, "
              f"VAF={counts['rank_vafrank']}; new read-QC={len(pending) if evaluate else 0}", flush=True)
        if counts["rank_spatial"] >= spatial_min and counts["rank_vafrank"] >= vaf_min:
            return rows, evidence, top_n, counts
        if top_n >= maximum:
            raise SystemExit(f"Rankings exhausted: eligible spatial={counts['rank_spatial']} "
                             f"(need {spatial_min}), VAF={counts['rank_vafrank']} (need {vaf_min}). "
                             "QC/annotation thresholds were not relaxed.")
        top_n += step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-metric")
    parser.add_argument("--vafrank-raw-candidates")
    parser.add_argument("--annotated-vcf")
    parser.add_argument("--solid-germline-list")
    parser.add_argument("--out-tsv", required=True)
    parser.add_argument("--qc-output", required=True)
    parser.add_argument("--top-n", type=int, default=defaults.ADMISSION_FROM_TOP_N_PER_RANKING)
    parser.add_argument("--mm-ranking", choices=("exclude", "separate", "joint"), default="exclude")
    parser.add_argument("--bam")
    parser.add_argument("--original-bam", help="Deprecated compatibility option; QC uses the curated BAM only.")
    parser.add_argument("--reference-fasta", help="Matching reference for on-demand missing NM.")
    parser.add_argument("--skip-read-qc", action="store_true")
    parser.add_argument("--include-secondary", action="store_true")
    parser.add_argument("--read-name-rewrite", choices=("none", "tenx-cb", "xy-tags"), default="none")
    parser.add_argument("--samtools", default="samtools")
    parser.add_argument("--threads", type=int, default=defaults.STANDALONE_THREADS)
    parser.add_argument("--max-depth", type=int, default=defaults.RNA_VARIANT_QC_MAX_DEPTH)
    parser.add_argument("--chunk-size", type=int, default=defaults.RNA_VARIANT_QC_CHUNK_SIZE)
    parser.add_argument("--subsample-frac", type=float, default=defaults.RNA_VARIANT_QC_SUBSAMPLE_FRAC)
    parser.add_argument("--subsample-seed", type=int, default=defaults.QC_STANDALONE_SUBSAMPLE_SEED)
    parser.add_argument("--sample-desc")
    parser.add_argument("--ffpe-filter", default=defaults.FFPE_FILTER_MODE, choices=("none", "stranded", "unstranded"))
    parser.add_argument("--strip-exclude", action="store_true")
    parser.add_argument("--spot-meta-tsv")
    args = parser.parse_args()
    if args.top_n <= 0 or (not args.skip_read_qc and not args.bam):
        parser.error("positive --top-n and a BAM (unless --skip-read-qc) are required")
    if args.annotated_vcf and not Path(args.annotated_vcf).is_file():
        parser.error(f"Missing annotated VCF: {args.annotated_vcf}")
    ranked = {}
    add_metric_top(ranked, args.variant_metric, sys.maxsize, args.mm_ranking)
    add_vafrank_top(ranked, args.vafrank_raw_candidates, sys.maxsize, args.mm_ranking)
    annotations = load_variant_annotation_failures(args.annotated_vcf)
    if args.skip_read_qc and Path(args.qc_output).is_file():
        # Disabling new read-QC still respects known failures, as training does.
        annotations.update(load_variant_quality_failures(args.qc_output))
    germline = set(load_solid_variant_list(args.solid_germline_list, option_name="--solid-germline-list"))
    options = dict(samtools=args.samtools, threads=args.threads, max_depth=args.max_depth,
                   chunk_size=args.chunk_size, subsample_frac=args.subsample_frac,
                   subsample_seed=args.subsample_seed, sample_desc=args.sample_desc,
                   ffpe_filter_mode=args.ffpe_filter, strip_exclude=args.strip_exclude,
                   spot_meta_tsv=args.spot_meta_tsv, include_secondary=args.include_secondary,
                   read_name_rewrite=args.read_name_rewrite,
                   original_bam_path=args.original_bam, reference_fasta=args.reference_fasta)
    context = None if args.skip_read_qc else make_qc_context(args.bam, **options)
    evidence = {}
    read_cache = Path(args.qc_output + ".read_qc.tsv")
    if context is not None:
        evidence = load_verified_evidence(read_cache, context)
    rows, evidence, top_n, counts = extend_candidates(
        ranked, top_n=args.top_n, spatial_min=defaults.SPATIAL_INITIAL_TOP_N if args.variant_metric else 0,
        vaf_min=defaults.VAFRANK_INITIAL_TOP_N if args.vafrank_raw_candidates else 0, annotations=annotations,
        germline=germline, evidence=evidence, mm_ranking=args.mm_ranking,
        evaluate=None if args.skip_read_qc else lambda variants: filter_rna_variant_quality(
            variants=variants, bam_path=args.bam, **options),
    )
    metadata = {r["variant"]: dict(r, mm_ranking=args.mm_ranking) for r in rows}
    placeholder = [{"variant_id": r["variant"], "status": "PASS"} for r in rows]
    write_qc_manifest_tsv(placeholder, metadata, args.out_tsv)
    if context is not None:
        write_tsv(list(evidence.values()), str(read_cache))
        write_qc_context(read_cache, context)
        results = [evidence.get(r["variant"], {"variant_id": r["variant"], "status": "PASS"}) for r in rows]
        write_qc_manifest_tsv(results, metadata, args.qc_output)
        write_qc_context(Path(args.qc_output), context)
    Path(args.out_tsv + ".selection.json").write_text(json.dumps({
        "initial_top_n": args.top_n, "effective_top_n": top_n,
        "eligible_spatial": counts["rank_spatial"], "eligible_vaf": counts["rank_vafrank"],
        "read_qc_enabled": context is not None,
    }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
