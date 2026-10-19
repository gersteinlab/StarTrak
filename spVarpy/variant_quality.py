from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Mapping, Optional, TextIO


def _open_text(path: str | Path) -> TextIO:
    text = str(path)
    if text.endswith(".gz"):
        return gzip.open(text, "rt")
    return open(text, "rt")


def normalize_variant_chrom(chrom: object) -> str:
    value = str(chrom).strip()
    if value.lower().startswith("chr"):
        value = value[3:]
    if value.upper() in {"M", "MT"}:
        return "M"
    return value


def normalize_variant_pos(pos: object) -> str:
    text = str(pos).strip()
    try:
        return str(int(float(text)))
    except Exception:
        return text


def variant_quality_key_from_fields(chrom: object, pos: object, ref: object, alt: object) -> Optional[str]:
    chrom_text = normalize_variant_chrom(chrom)
    pos_text = normalize_variant_pos(pos)
    ref_text = str(ref).strip().upper()
    alt_text = str(alt).strip().upper()
    if not chrom_text or not pos_text or not ref_text or not alt_text:
        return None
    return f"{chrom_text}:{pos_text}:{ref_text}:{alt_text}"


def variant_quality_key(variant: object) -> Optional[str]:
    text = str(variant).strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) == 4:
        return variant_quality_key_from_fields(parts[0], parts[1], parts[2], parts[3])
    if len(parts) == 3 and ">" in parts[2]:
        ref, alt = parts[2].split(">", 1)
        return variant_quality_key_from_fields(parts[0], parts[1], ref, alt)
    return None


def load_variant_quality_failures(path: str | Path | None) -> dict[str, str]:
    if path is None or str(path).strip() == "":
        return {}
    tsv_path = Path(str(path))
    if not tsv_path.exists():
        return {}
    failures: dict[str, str] = {}
    with _open_text(tsv_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            return failures
        for row in reader:
            status = str(row.get("status", "")).strip().upper()
            if status in {"", "PASS"}:
                continue
            key = variant_quality_key_from_fields(
                row.get("chrom", ""),
                row.get("pos", ""),
                row.get("ref", ""),
                row.get("alt", ""),
            )
            if key is None:
                key = variant_quality_key(row.get("variant_id", ""))
            if key is None:
                continue
            reason = str(row.get("filter_reasons", "")).strip() or status
            if key in failures and failures[key] != reason:
                seen = set(failures[key].split(";"))
                extra = [item for item in reason.split(";") if item and item not in seen]
                if extra:
                    failures[key] = ";".join([failures[key], *extra])
            else:
                failures[key] = reason
    return failures


def load_variant_quality_evidence(path: str | Path | None) -> dict[str, str]:
    """Return evaluated statuses; a preselection PASS with empty metrics is unknown.

    Keys use ``variant_quality_key``. MM read QC is a separate explicit lineage
    exception and must never establish uniquely mapped QC evidence.
    """
    if path is None or str(path).strip() == "":
        return {}
    if not Path(path).is_file():
        raise ValueError(f"Missing RNA quality TSV: {path}")
    columns = ("QMean", "diff_mismatch", "p_mismatches", "median_ALT_dist2end",
               "diff_dist2end", "p_dist2end")
    evidence: dict[str, str] = {}
    with _open_text(path) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            variant = str(row.get("variant_id", row.get("variant", ""))).strip()
            if variant.startswith("mm_"):
                continue
            status = str(row.get("status", "")).strip()
            key = variant_quality_key(variant)
            if key is None or status.upper() in {"", "NOT_EVALUATED", "UNKNOWN", "NA"}:
                continue
            # The QC writer emits NA for unavailable metrics; raw manifests leave them empty.
            has_metric = any(str(row.get(column, "")).strip() for column in columns)
            if status.upper() != "PASS" or has_metric:
                evidence[key] = status
    return evidence


def _append_failure_reason(failures: dict[str, str], key: str, reason: str) -> None:
    reason = str(reason).strip()
    if not key or not reason:
        return
    if key in failures and failures[key] != reason:
        seen = set(item for item in failures[key].split(";") if item)
        extra = [item for item in reason.split(";") if item and item not in seen]
        if extra:
            failures[key] = ";".join([failures[key], *extra])
    else:
        failures[key] = reason


def load_variant_annotation_failures(path: str | Path | None) -> dict[str, str]:
    """Load known SNP/RNA-edit exclusions from a varanno annotated VCF."""
    if path is None or str(path).strip() == "":
        return {}
    vcf_path = Path(str(path))
    if not vcf_path.exists():
        return {}
    failures: dict[str, str] = {}
    with _open_text(vcf_path) as handle:
        for raw_line in handle:
            if not raw_line or raw_line.startswith("#"):
                continue
            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) < 8:
                continue
            chrom, pos, ref, alt_text, info = fields[0], fields[1], fields[3], fields[4], fields[7]
            info_keys = set(item.split("=", 1)[0] for item in info.split(";") if item and item != ".")
            reasons: list[str] = []
            if "IN_VCF" in info_keys or "AF" in info_keys or any(key.startswith("VCF_AF") for key in info_keys):
                reasons.append("SNP")
            if "IN_RNAEDIT" in info_keys or "IN_REDI" in info_keys:
                reasons.append("RNAEDIT")
            if not reasons:
                continue
            reason = ";".join(reasons)
            for alt in alt_text.split(","):
                key = variant_quality_key_from_fields(chrom, pos, ref, alt)
                if key is not None:
                    _append_failure_reason(failures, key, reason)
    return failures


def merge_variant_failure_maps(*maps: Mapping[str, str] | None) -> dict[str, str]:
    failures: dict[str, str] = {}
    for mapping in maps:
        if not mapping:
            continue
        for key, reason in mapping.items():
            _append_failure_reason(failures, str(key), str(reason))
    return failures


def variant_failure_reason(variant: object, failures: Mapping[str, str]) -> str:
    if not failures:
        return ""
    key = variant_quality_key(variant)
    if key is None:
        return ""
    return str(failures.get(key, "")).strip()


def variant_failed_quality(variant: object, failures: Mapping[str, str]) -> bool:
    if not failures:
        return False
    key = variant_quality_key(variant)
    return key is not None and key in failures
