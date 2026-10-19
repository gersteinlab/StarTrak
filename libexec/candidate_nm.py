"""Candidate-only NM from the same curated BAM used by all other QC."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from nm_provenance import MARKER, _marker, existing_nm, reference_identity
from qc_cache import content_digest, file_identity

CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


class NMUnavailableError(ValueError):
    """Requested NM evidence cannot be prepared with the stated source."""


def _run(cmd, **kwargs):
    try:
        return subprocess.run(cmd, check=True, text=True, capture_output=True, **kwargs).stdout
    except subprocess.CalledProcessError as exc:
        raise NMUnavailableError(f"NM preparation failed: {cmd[1]}: {exc.stderr}") from exc


def _header(bam, samtools):
    return _run([samtools, "view", "-H", str(bam)])


def _lengths(header):
    result = {}
    for line in header.splitlines():
        if line.startswith("@SQ\t"):
            fields = dict(item.split(":", 1) for item in line.split("\t")[1:])
            result[fields["SN"]] = int(fields["LN"])
    return result


def _covers_locus(fields, positions):
    if int(fields[1]) & 4 or fields[9] == "*" or fields[5] == "*":
        return False
    pos = int(fields[3])
    for length, operation in CIGAR_RE.findall(fields[5]):
        length = int(length)
        if operation in "M=X":
            idx = bisect_left(positions, pos)
            if idx < len(positions) and positions[idx] < pos + length:
                return True
        if operation in "MDN=X":
            pos += length
    return False


def _fetch(bam, loci, directory, samtools):
    bed = directory / "loci.bed"
    bed.write_text("".join(f"{chrom}\t{pos - 1}\t{pos}\n" for chrom, pos in loci))
    if not loci:
        return
    with tempfile.TemporaryFile(mode="w+") as errors:
        proc = subprocess.Popen([samtools, "view", "-M", "-L", str(bed), str(bam)],
                                stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            for line in proc.stdout:
                yield line.rstrip("\n").split("\t")
            if proc.wait():
                errors.seek(0)
                raise NMUnavailableError("Indexed candidate fetch failed: " + errors.read())
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            proc.stdout.close()


def _write_bam(path, header, records, samtools, threads):
    _run([samtools, "view", "-@", str(max(0, threads - 1)), "-b", "-o", str(path), "-"],
         input=header + "".join("\t".join(fields) + "\n" for fields in records))


def _record_evidence(fields):
    return tuple(fields[:11]) + tuple(sorted(tag for tag in fields[11:] if tag[:2] not in {"NM", "MD"}))


def _calculate_missing(records, header, reference, directory, samtools, threads):
    if any(existing_nm(fields) is not None for fields in records):
        raise AssertionError("Existing NM must never reach calmd")
    reference_identity(reference)
    fai = {line.split("\t")[0]: int(line.split("\t")[1])
           for line in Path(str(reference) + ".fai").read_text().splitlines()}
    lengths = _lengths(header)
    for chrom in {fields[2] for fields in records}:
        if chrom not in fai or fai[chrom] != lengths.get(chrom):
            raise NMUnavailableError(f"BAM/reference contig mismatch: {chrom}")
    subset = directory / "missing.bam"
    _write_bam(subset, header, records, samtools, threads)
    text = _run([samtools, "calmd", "-@", str(max(0, threads - 1)), str(subset), str(reference)])
    filled = [line.split("\t") for line in text.splitlines() if line and not line.startswith("@")]
    if len(filled) != len(records):
        raise NMUnavailableError("calmd changed the number of selected records")
    for before, after in zip(records, filled):
        if _record_evidence(before) != _record_evidence(after) or existing_nm(after) is None:
            raise NMUnavailableError("calmd changed source evidence or failed to supply NM")
    return filled


def _check_recorded_identity(prior, name):
    current = file_identity(prior["path"])
    if current.get("missing"):
        return False
    if any(current.get(key) != prior.get(key) for key in ("path", "size", "mtime_ns")):
        raise NMUnavailableError(f"Recorded {name} identity changed: {prior['path']}")
    if "fai_sha256" in prior and reference_identity(prior["path"])["fai_sha256"] != prior["fai_sha256"]:
        raise NMUnavailableError(f"Recorded {name} FASTA index changed")
    return True


def _log(summary, cache_hit):
    concise = {key: value for key, value in summary.items() if key not in {"cache_context", "provenance"}}
    print("[INFO] candidate-only NM " + json.dumps(dict(concise, cache_hit=cache_hit), sort_keys=True), file=sys.stderr)


@contextmanager
def prepare_variant_nm_bam(bam_path, variants, original_bam_path=None, reference_fasta=None,
                           samtools="samtools", threads=1, tmp_dir=None, read_name_rewrite="none",
                           cache_dir=None):
    """Yield source reads for NM-only QC, retaining a completed cache if requested.

    Invoke only for loci lacking NM after other QC passes. Curated QNAMEs,
    CIGARs, sequences and ordering remain unchanged. Read filters stay with QC.
    original_bam_path is accepted for compatibility and is never read.
    """
    if threads < 1:
        raise ValueError("threads must be at least one")
    curated = Path(bam_path).resolve()
    selected = curated
    source = "curated"
    header = _header(curated, samtools)
    source_identity = file_identity(curated)
    marker = _marker(header)
    prior_reference = (marker or {}).get("reference", {})
    reference = str(Path(reference_fasta).resolve()) if reference_fasta else prior_reference.get("path")
    reference_id = file_identity(reference) if reference else None
    from variant_quality_filter import _resolve_contig_from_refs
    lengths = _lengths(header)
    variants = list(variants)
    loci = set()
    for variant in variants:
        contig = _resolve_contig_from_refs(set(lengths), str(variant.chrom))
        if contig is not None:
            loci.add((contig, int(variant.pos)))
    if any(pos < 1 for _, pos in loci):
        raise ValueError("Candidate coordinates must be positive and 1-based")
    order = {chrom: i for i, chrom in enumerate(lengths)}
    loci = sorted(loci, key=lambda pair: (order[pair[0]], pair[1]))
    positions = defaultdict(list)
    for chrom, pos in loci:
        positions[chrom].append(pos)
    context = {"metric": "curated_only_standard_NM_v1", "source": source,
               "source_bam": source_identity, "reference": reference_id, "loci": loci,
               "reference_fai_sha256": content_digest(reference + ".fai") if reference and Path(reference + ".fai").is_file() else None,
               "helper_sha256": content_digest(__file__)}
    # JSON roundtrip makes stored tuple/list representation identical for reuse.
    context = json.loads(json.dumps(context, sort_keys=True))
    cache = Path(cache_dir).absolute() if cache_dir else None
    cached_bam = None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
        cached_bam = cache / (key + ".bam")
        sidecar = Path(str(cached_bam) + ".nm_provenance.json")
        valid_cache = False
        try:
            saved = json.loads(sidecar.read_text())
            valid_cache = (saved["cache_context"] == context and saved["output_identity"] == file_identity(cached_bam)
                           and Path(str(cached_bam) + ".bai").is_file())
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if valid_cache:
            _log(saved, True)
            yield str(cached_bam)
            return
    base = cache or (Path(tmp_dir) if tmp_dir else None)
    if base:
        base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="variant_nm.", dir=base) as directory:
        work = Path(directory)
        records = list(_fetch(selected, loci, work, samtools))
        counts = Counter(candidate_loci=len(loci), requested_variants=len(variants), scoped_records=len(records),
                         existing_nm_preserved=0, calmd_records=0)
        missing = defaultdict(list)
        for idx, fields in enumerate(records):
            if not _covers_locus(fields, positions[fields[2]]):
                counts["records_without_candidate_base"] += 1
            elif existing_nm(fields) is None:
                missing[fields[2]].append(idx)
            else:
                counts["existing_nm_preserved"] += 1
        if missing and reference and reference_fasta is None and prior_reference:
            if not _check_recorded_identity(prior_reference, "reference"):
                reference = None
        if missing and reference:
            workers = min(threads, len(missing))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = []
                for i, indices in enumerate(missing.values()):
                    part = work / f"contig_{i}"
                    part.mkdir()
                    future = pool.submit(_calculate_missing, [records[idx] for idx in indices], header,
                                         reference, part, samtools, max(1, threads // workers))
                    futures.append((indices, future))
                for indices, future in futures:
                    for idx, filled in zip(indices, future.result()):
                        records[idx] = filled
                        counts["calmd_records"] += 1
        elif missing:
            counts["missing_nm_unresolved_records"] = sum(map(len, missing.values()))
            print("[WARN] NM remains unavailable: a matching FASTA is required to calculate absent NM at these loci", file=sys.stderr)
        provenance = {"schema": 1, "source": source, "input": source_identity,
                      "reference": reference_id or {},
                      "validation": "variant_level_source_NM_existing_preserved_only_missing_calculated"}
        output_header = "\n".join(line for line in header.splitlines() if not line.startswith(MARKER)) + "\n"
        output = work / "variant_nm.bam"
        _write_bam(output, output_header, records, samtools, threads)
        _run([samtools, "index", "-@", str(max(0, threads - 1)), str(output)])
        for name, identity in (("source BAM", source_identity), ("reference", reference_id)):
            if identity and file_identity(identity["path"]) != identity:
                raise NMUnavailableError(f"{name} changed during variant-level NM preparation")
        summary = {"operation": "curated_only_nm", "nm_scope": "curated_candidates",
                   "distribution_source": source, "source_bam": source_identity, "reference": reference_id,
                   "curated_bam": file_identity(curated), "counts": dict(counts), "threads": threads,
                   "read_matching_performed": False, "provenance": provenance, "cache_context": context}
        if cached_bam:
            os.replace(output, cached_bam)
            os.replace(str(output) + ".bai", str(cached_bam) + ".bai")
            output = cached_bam
        summary["output_identity"] = file_identity(output)
        metadata = work / "ready.json"
        metadata.write_text(json.dumps(summary, indent=2) + "\n")
        os.replace(metadata, str(output) + ".nm_provenance.json")  # Completion marker is published last.
        _log(summary, False)
        yield str(output)


# Import compatibility only: this alias also uses the variant-level path.
