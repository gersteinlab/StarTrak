"""Keep MM ranking/candidate scope consistent across metric, QC and encode."""


def is_mm_variant(row):
    variant = str(row.get("variant", row.get("variant_id", ""))).strip()
    return variant.startswith("mm_") or any(
        str(row.get(key, "")).strip().lower().replace("-", "_")
        in {"mm", "multimapping", "multi_mapping"}
        for key in ("type", "source")
    )


def ranking_groups(rows, mode):
    if mode == "joint":
        return [rows]
    normal = [row for row in rows if not is_mm_variant(row)]
    if mode == "exclude":
        return [normal]
    return [normal, [row for row in rows if is_mm_variant(row)]]


def validate_rank_scope(rows, mode, path):
    if not any(is_mm_variant(row) for row in rows):
        return
    # Legacy mixed top-1000 files used a joint quota and may have truncated
    # normal candidates. Renumbering those rows cannot recover the missing ones.
    expected_joint = mode == "joint"
    if any((str(row.get("mm_ranking", "") or "joint") == "joint") != expected_joint for row in rows):
        raise SystemExit(
            f"Candidate ranking scope does not match mm-ranking={mode}: {path}. "
            "Rerun the vafrank and varqc substages with the requested multiple-mapping mode; "
            "a previously truncated mixed top-N cannot be reused as independent rankings."
        )
