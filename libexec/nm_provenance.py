#!/usr/bin/env python3
"""Keep original-alignment QC burden separate from current-alignment NM/MD."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

MARKER = "@CO\tStarTrakNM:v1\t"
SOURCES = {"original", "fragment"}


def _header(path, samtools):
    return subprocess.check_output([samtools, "view", "-H", str(path)], text=True)


def _marker(header):
    found = []
    for line in header.splitlines():
        if line.startswith(MARKER):
            value = json.loads(line[len(MARKER):])
            if value.get("schema") != 1 or value.get("source") not in SOURCES:
                raise ValueError("Invalid StarTrak NM provenance header")
            if not isinstance(value.get("reference"), dict) or not isinstance(value.get("input"), dict):
                raise ValueError("Incomplete StarTrak NM provenance header")
            found.append(value)
    if found and any(v != found[0] for v in found):
        raise ValueError("Conflicting StarTrak NM provenance headers")
    return found[0] if found else None


def read_nm_provenance(input_bam, samtools="samtools"):
    """Read the trusted pipeline marker without scanning alignment records."""
    return _marker(_header(input_bam, samtools))


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _reference_identity(reference):
    result = _identity(reference)
    fai = Path(str(reference) + ".fai")
    if not fai.is_file():
        raise ValueError(f"Reference index is required (reference is never modified): {fai}")
    result["fai_sha256"] = hashlib.sha256(fai.read_bytes()).hexdigest()
    return result


def reference_identity(reference):
    """Identity used by both provenance preparation and pipeline resume checks."""
    return _reference_identity(Path(reference).resolve())


def _tags(fields):
    return {t[:2]: t.split(":", 2)[2] for t in fields[11:] if len(t.split(":", 2)) == 3}


def _set_tags(fields, remove, additions):
    return fields[:11] + [t for t in fields[11:] if t[:2] not in remove] + additions


def _scoreable(fields):
    return not int(fields[1]) & 4 and fields[5] != "*" and fields[9] != "*"


def _sam_records(proc):
    for line in proc.stdout:
        if not line.startswith("@"):
            yield line.rstrip("\n").split("\t")


def existing_nm(fields):
    """Return an existing nonnegative integer NM, or None; never validate its value."""
    values = [tag for tag in fields[11:] if tag.startswith('NM:')]
    if not values:
        return None
    try:
        if len(values) != 1 or not values[0].startswith('NM:i:'):
            raise ValueError
        value = int(values[0][5:])
        if value < 0:
            raise ValueError
    except ValueError:
        raise ValueError(f'Malformed NM on {fields[0]}; existing values are not replaced') from None
    return value


def _missing_subset(input_bam, subset, header, samtools, threads):
    """Extract only mapped, calculable records whose NM tag is absent."""
    count, contigs = 0, set()
    with tempfile.TemporaryFile(mode='w+') as errors:
        reader = subprocess.Popen([samtools, 'view', str(input_bam)], stdout=subprocess.PIPE, stderr=errors, text=True)
        writer = subprocess.Popen([samtools, 'view', '-@', str(threads), '-b', '-o', str(subset), '-'], stdin=subprocess.PIPE, stderr=errors, text=True)
        try:
            writer.stdin.write(header)
            for fields in _sam_records(reader):
                if existing_nm(fields) is None and _scoreable(fields):
                    writer.stdin.write('\t'.join(fields) + '\n')
                    count += 1
                    contigs.add(fields[2])
            writer.stdin.close()
            if reader.wait() or writer.wait():
                errors.seek(0)
                raise RuntimeError('Missing-NM extraction failed: ' + collections_tail(errors, 12))
        finally:
            for proc in (reader, writer):
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except BrokenPipeError:
                            pass
    return count, contigs


def _rewrite(input_bam, output_bam, reference_fasta, *, source, require_provenance, samtools, threads):
    input_bam, output_bam = Path(input_bam).resolve(), Path(output_bam).resolve()
    if input_bam == output_bam:
        raise ValueError('Input and output BAM must differ; original input is never overwritten')
    if threads < 1:
        raise ValueError('threads must be at least 1')
    identity = _identity(input_bam)
    header = _header(input_bam, samtools)
    provenance = _marker(header)
    if require_provenance and not provenance and source is None:
        raise ValueError('Missing NM provenance; prepare original input or explicitly declare fragment fallback')
    creating = source is not None and provenance is None
    counts = {k: 0 for k in ('records', 'scoreable', 'unscoreable', 'NM_missing', 'NM_filled', 'NM_changed', 'NM_unchanged', 'provenance_created', 'provenance_preserved')}
    output_bam.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output_bam.name + '.nm.', dir=output_bam.parent) as directory:
        work = Path(directory)
        missing, corrected = work / 'missing_only.bam', work / 'missing_filled.bam'
        nmissing, contigs = _missing_subset(input_bam, missing, header, samtools, threads)
        reference = provenance['reference'] if provenance else {}
        if nmissing:
            if reference_fasta is None:
                raise ValueError('Matching reference FASTA is required only to fill missing NM')
            new_reference = reference_identity(reference_fasta)
            if reference and reference != new_reference:
                raise ValueError('Reference identity differs from NM provenance')
            reference = new_reference
            with open(str(Path(reference_fasta).resolve()) + '.fai') as handle:
                ref_lengths = {f[0]: int(f[1]) for line in handle if (f := line.split('\t'))}
            for line in header.splitlines():
                if line.startswith('@SQ\t'):
                    sq = dict(f.split(':', 1) for f in line.split('\t')[1:] if ':' in f)
                    if sq['SN'] in contigs and (sq['SN'] not in ref_lengths or int(sq['LN']) != ref_lengths[sq['SN']]):
                        raise ValueError(f"BAM/reference contig mismatch: {sq['SN']}")
            with open(corrected, 'wb') as output, tempfile.TemporaryFile(mode='w+') as errors:
                result = subprocess.run([samtools, 'calmd', '-b', '-@', str(max(0, threads - 1)), str(missing), str(reference_fasta)], stdout=output, stderr=errors)
                errors.seek(0)
                diagnostic = collections_tail(errors, 12)
                if result.returncode:
                    raise RuntimeError('calmd failed on missing-NM subset: ' + diagnostic)
                if diagnostic:
                    print('[INFO] Missing-only calmd: ' + diagnostic, file=sys.stderr)
        if creating:
            provenance = {'schema': 1, 'source': source, 'reference': reference, 'input': identity,
                          'validation': 'existing_NM_accepted_without_revalidation'}
        elif provenance:
            provenance = dict(provenance, reference=reference)
        header = '\n'.join(line for line in header.splitlines() if not line.startswith(MARKER)) + '\n'
        if provenance:
            header += MARKER + json.dumps(provenance, sort_keys=True, separators=(',', ':')) + '\n'
        staged = work / 'ready.bam'
        processes = []
        with tempfile.TemporaryFile(mode='w+') as errors:
            try:
                old = subprocess.Popen([samtools, 'view', str(input_bam)], stdout=subprocess.PIPE, stderr=errors, text=True)
                processes.append(old)
                current = None
                if nmissing:
                    current = subprocess.Popen([samtools, 'view', str(corrected)], stdout=subprocess.PIPE, stderr=errors, text=True)
                    processes.append(current)
                filled = _sam_records(current) if current else iter(())
                writer = subprocess.Popen([samtools, 'view', '-@', str(threads), '-b', '-o', str(staged), '-'], stdin=subprocess.PIPE, stderr=errors, text=True)
                processes.append(writer)
                writer.stdin.write(header)
                for before in _sam_records(old):
                    counts['records'] += 1
                    nm = existing_nm(before)
                    had_nm = nm is not None
                    after = before.copy()
                    if (creating or provenance is None) and ({'zN', 'zP'} & _tags(before).keys()):
                        raise ValueError(f'Unmarked input already contains reserved zN/zP tags: {before[0]}')
                    mapped = not int(before[1]) & 4
                    if nm is not None:
                        if mapped:
                            counts['NM_unchanged'] += 1
                    elif mapped:
                        counts['NM_missing'] += 1
                        if _scoreable(before):
                            calculated = next(filled, None)
                            if calculated is None or calculated[:11] != before[:11]:
                                raise RuntimeError('Missing-NM subset order/alignment core changed')
                            nm = existing_nm(calculated)
                            md = _tags(calculated).get('MD')
                            if nm is None or md is None:
                                raise RuntimeError(f'calmd did not supply missing NM/MD for {before[0]}')
                            after = _set_tags(before, {'NM', 'MD'}, [f'NM:i:{nm}', 'MD:Z:' + md])
                            counts['NM_filled'] += 1
                        else:
                            counts['unscoreable'] += 1
                    if mapped and nm is not None:
                        counts['scoreable'] += 1
                        if creating:
                            after += [f'zN:i:{nm}', 'zP:Z:' + ('original' if had_nm else source)]
                            counts['provenance_created'] += 1
                        elif provenance:
                            prior = _tags(before)
                            if prior.get('zP') not in SOURCES or 'zN' not in prior or int(prior['zN']) < 0 or not any(tag.startswith('zN:i:') for tag in before[11:]):
                                raise RuntimeError(f'Missing/invalid per-read zN/zP under provenance marker: {before[0]}')
                            counts['provenance_preserved'] += 1
                    elif mapped and creating:
                        after += ['zP:Z:' + source]
                    writer.stdin.write('\t'.join(after) + '\n')
                if next(filled, None) is not None or counts['NM_filled'] != nmissing:
                    raise RuntimeError('Missing-NM subset did not merge exactly')
                writer.stdin.close()
                for process in processes:
                    if process.wait():
                        errors.seek(0)
                        raise RuntimeError('samtools merge-back failed: ' + collections_tail(errors, 12))
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                    process.wait()
                    for stream in (process.stdin, process.stdout):
                        if stream is not None and not stream.closed:
                            try:
                                stream.close()
                            except BrokenPipeError:
                                pass
        if _identity(input_bam) != identity or (nmissing and reference_identity(reference_fasta) != reference):
            raise RuntimeError('Input BAM or reference changed during missing-NM preparation')
        subprocess.run([samtools, 'quickcheck', str(staged)], check=True)
        subprocess.run([samtools, 'index', '-@', str(threads), str(staged)], check=True)
        report = {'schema': 1, 'operation': 'fill_missing_nm', 'NM_recomputed': bool(nmissing), 'existing_NM_recomputed': False,
                  'provenance': provenance, 'input': identity, 'reference': reference, 'counts': counts}
        sidecar = work / 'ready.json'
        sidecar.write_text(json.dumps(report, indent=2) + '\n')
        os.replace(staged, output_bam)
        os.replace(str(staged) + '.bai', str(output_bam) + '.bai')
        for old_index in (Path(str(output_bam) + '.csi'), output_bam.with_suffix('.bai'), output_bam.with_suffix('.csi')):
            if old_index != Path(str(output_bam) + '.bai'):
                old_index.unlink(missing_ok=True)
        os.replace(sidecar, str(output_bam) + '.nm_provenance.json')
    print('[INFO] Missing-only NM preparation ' + json.dumps(counts, sort_keys=True), file=sys.stderr)
    if source == 'fragment' and counts['NM_missing']:
        print('[WARN] Missing NM uses fragment fallback; original complete-read burden is unavailable', file=sys.stderr)
    if counts['unscoreable']:
        print('[WARN] Missing NM cannot be filled without usable sequence/CIGAR; evidence remains missing', file=sys.stderr)
    return report


def collections_tail(lines, n):
    from collections import deque
    return "".join(deque(lines, maxlen=n)).strip()


def prepare_nm_bam(input_bam, output_bam, reference_fasta=None, source="original", samtools="samtools", threads=1):
    """Preserve existing NM; compute missing original/fragment NM and retain zN."""
    if source not in SOURCES:
        raise ValueError("source must be original or fragment")
    return _rewrite(input_bam, output_bam, reference_fasta, source=source, require_provenance=False, samtools=samtools, threads=threads)


def recalculate_current_nm(input_bam, output_bam, reference_fasta=None, require_provenance=True, samtools="samtools", threads=1):
    """Fill absent NM/MD only; newly split children have these tags removed."""
    return _rewrite(input_bam, output_bam, reference_fasta, source=None, require_provenance=require_provenance, samtools=samtools, threads=threads)


def preserve_existing_nm(input_bam, output_bam, reference_fasta=None, samtools="samtools", threads=1):
    """Retain existing NM regardless of pairing or SEQ; absent NM returns False.

    This does not verify NM against FASTA and never calls calmd. Its header records
    that distinction. Malformed NM raises an error; input and existing outputs are never overwritten on failure.
    """
    input_bam, output_bam = Path(input_bam).resolve(), Path(output_bam).resolve()
    if input_bam == output_bam:
        raise ValueError("Input and output BAM must differ; original input is never overwritten")
    if threads < 1:
        raise ValueError("threads must be at least 1")
    input_identity = _identity(input_bam)
    reference = {}
    header = _header(input_bam, samtools)
    if _marker(header) is not None:
        raise ValueError("Input already has NM provenance; reuse the marked BAM")
    provenance = {"schema": 1, "source": "original", "reference": reference,
                  "input": input_identity, "validation": "existing_nm_unverified"}
    header += MARKER + json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n"
    counts = {"records": 0, "mapped_with_existing_NM": 0, "unmapped": 0, "NM_changed": 0}
    output_bam.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output_bam.name + ".existing_nm.", dir=output_bam.parent) as directory:
        work = Path(directory)
        staged = work / "ready.bam"
        processes = []
        rejection = None
        with open(work / "view.stderr", "w+") as viewerr, open(work / "write.stderr", "w+") as writeerr:
            try:
                reader = subprocess.Popen([samtools, "view", str(input_bam)], stdout=subprocess.PIPE, stderr=viewerr, text=True)
                processes.append(reader)
                writer = subprocess.Popen([samtools, "view", "-@", str(threads), "-b", "-o", str(staged), "-"], stdin=subprocess.PIPE, stderr=writeerr, text=True)
                processes.append(writer)
                writer.stdin.write(header)
                for fields in _sam_records(reader):
                    counts["records"] += 1
                    if {"zN", "zP"} & _tags(fields).keys():
                        raise ValueError(f"Unmarked input already contains reserved zN/zP tags: {fields[0]}")
                    flag = int(fields[1])
                    if flag & 4:
                        counts["unmapped"] += 1
                    else:
                        nm = existing_nm(fields)
                        if nm is None:
                            rejection = f"mapped record {fields[0]} is missing standard NM"
                            break
                        counts["mapped_with_existing_NM"] += 1
                        fields = fields + [f"zN:i:{nm}", "zP:Z:original"]
                    writer.stdin.write("\t".join(fields) + "\n")
                if rejection is None and reader.wait():
                    viewerr.seek(0)
                    raise RuntimeError("samtools view failed: " + collections_tail(viewerr, 12))
                if rejection is None and not counts["mapped_with_existing_NM"]:
                    rejection = "no mapped records with existing standard NM"
                if rejection:
                    print("[INFO] Existing NM cannot be retained: " + rejection, file=sys.stderr)
                    return False
                writer.stdin.close()
                for process in processes:
                    if process.wait():
                        raise RuntimeError(f"samtools subprocess failed: {process.args}")
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    process.wait()
                    for stream in (process.stdin, process.stdout):
                        if stream is not None and not stream.closed:
                            try:
                                stream.close()
                            except BrokenPipeError:
                                pass
        if _identity(input_bam) != input_identity:
            raise RuntimeError("Input BAM or reference changed during existing-NM preservation")
        subprocess.run([samtools, "quickcheck", str(staged)], check=True)
        subprocess.run([samtools, "index", "-@", str(threads), str(staged)], check=True)
        report = {"schema": 1, "operation": "preserve_existing_nm", "NM_recomputed": False,
                  "provenance": provenance, "input": input_identity, "reference": reference, "counts": counts}
        sidecar = work / "ready.json"
        sidecar.write_text(json.dumps(report, indent=2) + "\n")
        os.replace(staged, output_bam)
        os.replace(str(staged) + ".bai", str(output_bam) + ".bai")
        for old_index in (Path(str(output_bam) + ".csi"), output_bam.with_suffix(".bai"), output_bam.with_suffix(".csi")):
            if old_index != Path(str(output_bam) + ".bai"):
                old_index.unlink(missing_ok=True)
        os.replace(sidecar, str(output_bam) + ".nm_provenance.json")
    print("[INFO] Preserved existing standard NM on all mapped records; no calmd: " + json.dumps(counts, sort_keys=True), file=sys.stderr)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bam", required=True)
    parser.add_argument("--output-bam")
    parser.add_argument("--reference-fasta")
    parser.add_argument("--source", choices=sorted(SOURCES))
    parser.add_argument("--samtools", default="samtools")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="Header-only provenance check; exit 1 if absent")
    args = parser.parse_args()
    if args.check:
        provenance = read_nm_provenance(args.input_bam, args.samtools)
        if provenance:
            print(json.dumps(provenance, sort_keys=True))
        return 0 if provenance else 1
    if not args.output_bam or not args.source:
        parser.error("--output-bam and explicit --source are required unless --check; FASTA is only needed for missing NM")
    prepare_nm_bam(args.input_bam, args.output_bam, args.reference_fasta, source=args.source, samtools=args.samtools, threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
