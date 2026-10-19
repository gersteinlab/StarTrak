"""Provenance for reusable QC evidence; never scan or hash the BAM itself."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable


def file_identity(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    identity: dict[str, Any] = {"path": str(path)}
    try:
        stat = path.stat()
    except FileNotFoundError:
        return dict(identity, missing=True)
    return dict(identity, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                inode=stat.st_ino, ctime_ns=stat.st_ctime_ns)


def content_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def context_path(evidence: Path) -> Path:
    return evidence.with_name(evidence.name + ".qc_context.json")


def read_qc_context(
    evidence: Path, expected: dict[str, Any], variants: Iterable[str],
) -> set[str]:
    """Reject changed inputs; return legacy IDs that callers must re-evaluate."""
    variants = set(variants)
    sidecar = context_path(evidence)
    if not sidecar.is_file():
        unverified = variants
    else:
        try:
            data = json.loads(sidecar.read_text())
            if (data["schema"] != 1 or not isinstance(data["context"], dict)
                    or not isinstance(data["unverified_variant_ids"], list)
                    or not all(isinstance(v, str) for v in data["unverified_variant_ids"])):
                raise ValueError("invalid schema")
            if data["evidence_sha256"] != content_digest(evidence):
                raise ValueError("QC evidence changed after its provenance was recorded")
            unverified = variants.intersection(data["unverified_variant_ids"])
            if variants - unverified and data["context"] != expected:
                changed = sorted(key for key in set(expected) | set(data["context"])
                                 if expected.get(key) != data["context"].get(key))
                if changed:
                    raise ValueError("QC context mismatch: " + ", ".join(changed))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot reuse QC cache {evidence}: {exc}. "
                             "Use matching inputs/settings or explicitly regenerate this QC cache.") from exc
    if unverified:
        print(f"[WARN] Found {len(unverified)} legacy QC rows with unverified input/settings "
              f"provenance: {evidence}; these cannot verify current QC semantics.", file=sys.stderr)
    return unverified


def write_qc_context(
    evidence: Path, context: dict[str, Any], unverified_variants: Iterable[str] = (),
) -> None:
    data = {"schema": 1, "context": context,
            "evidence_sha256": content_digest(evidence),
            "unverified_variant_ids": sorted(set(unverified_variants))}
    sidecar = context_path(evidence)
    with tempfile.NamedTemporaryFile(mode="w", dir=sidecar.parent,
                                     prefix=sidecar.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.close()
            os.replace(temporary, sidecar)
        finally:
            temporary.unlink(missing_ok=True)
