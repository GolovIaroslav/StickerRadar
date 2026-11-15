"""Fail-closed validation for independent human reply-study inputs.

Read-only; this cannot certify reviewer independence or enable production use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _filled(value: object) -> bool:
    return isinstance(value, str) and len(value.strip()) >= 3


def _check_header(
    data: object, *, stage: str, hash_name: str, sha256: str,
    reviewer: str, field: str, id_field: str, expected_ids: set[int],
) -> list[dict]:
    if not isinstance(data, dict):
        raise ValueError("Reviewer JSON must be an object")
    if data.get("stage") != stage or data.get("reviewer") != reviewer:
        raise ValueError("Wrong review stage or reviewer")
    if data.get(hash_name) != sha256:
        raise ValueError("Frozen source/catalog hash mismatch")
    rows = data.get(field)
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError(f"Expected exactly {len(expected_ids)} {field}")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Every review row must be an object")
    ids = [row.get(id_field) for row in rows]
    if any(type(mid) is not int for mid in ids):
        raise ValueError(f"{id_field} must be an integer")
    if len(set(ids)) != len(ids) or set(ids) != expected_ids:
        raise ValueError(f"Duplicate or foreign {id_field}")
    return rows


def validate_source_labels(
    data: object, *, expected_ids: set[int], sha256: str, reviewer: str,
) -> dict[str, int]:
    """Accept human-filled scenario labels, including explicitly unclear cases."""
    rows = _check_header(
        data, stage="FROZEN_HUMAN_SOURCE_ELICITATION_EMPTY",
        hash_name="from_frozen_sources_sha256", sha256=sha256,
        reviewer=reviewer, field="sources", id_field="source_id",
        expected_ids=expected_ids,
    )
    unclear = 0
    for item in rows:
        mid = item["source_id"]
        tone = item.get("tone")
        if not isinstance(tone, str) or tone not in {"playful", "neutral", "serious", "unclear"}:
            raise ValueError(f"Source {mid}: invalid tone")
        if type(item.get("uncertain")) is not bool:
            raise ValueError(f"Source {mid}: uncertain must be boolean")
        sensitive = item.get("may_be_sensitive")
        if type(sensitive) is not bool and sensitive != "unknown":
            raise ValueError(f"Source {mid}: may_be_sensitive is ungraded")
        english = item.get("scenario_en")
        if english is not None and not _filled(english):
            raise ValueError(f"Source {mid}: invalid scenario_en")
        if item["uncertain"]:
            if tone != "unclear":
                raise ValueError(f"Source {mid}: uncertain needs unclear tone")
            unclear += 1
        else:
            if tone == "unclear":
                raise ValueError(f"Source {mid}: unclear needs uncertain=true")
            if not _filled(item.get("scenario_ru")):
                raise ValueError(f"Source {mid}: scenario_ru missing")
            if not _filled(item.get("desired_reply_ru")):
                raise ValueError(f"Source {mid}: desired_reply_ru missing")
    return {"reviewed": len(rows), "clear": len(rows) - unclear,
            "uncertain": unclear}


def validate_tag_reviews(
    data: object, *, expected_ids: set[int], sha256: str, reviewer: str,
) -> dict[str, int]:
    """Validate annotation decisions only; never sets production eligibility."""
    rows = _check_header(
        data, stage="UNAPPROVED_REPLY_TAG_REVIEW_EMPTY",
        hash_name="catalog_sha256", sha256=sha256,
        reviewer=reviewer, field="entries", id_field="media_id",
        expected_ids=expected_ids,
    )
    counts = {"approve": 0, "revise": 0, "quarantine": 0}
    for item in rows:
        mid = item["media_id"]
        decision = item.get("review_decision")
        if not isinstance(decision, str) or decision not in counts:
            raise ValueError(f"Media {mid}: review_decision missing or invalid")
        if decision == "revise" and not _filled(item.get("suggested_correction")):
            raise ValueError(f"Media {mid}: suggested_correction missing")
        if decision in {"revise", "quarantine"} and not _filled(item.get("reason")):
            raise ValueError(f"Media {mid}: reason missing")
        counts[decision] += 1
    return {"reviewed": len(rows), **counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("sources", "tags"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reviewer", choices=("A", "B"), required=True)
    args = parser.parse_args()
    reference_bytes = args.reference.read_bytes()
    reference = json.loads(reference_bytes)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    digest = hashlib.sha256(reference_bytes).hexdigest()
    try:
        if args.kind == "sources":
            ids = {int(entry["media_id"]) for entry in reference["sources"]}
            stats = validate_source_labels(
                payload, expected_ids=ids, sha256=digest, reviewer=args.reviewer,
            )
        else:
            ids = {int(entry["media_id"]) for entry in reference["entries"]}
            stats = validate_tag_reviews(
                payload, expected_ids=ids, sha256=digest, reviewer=args.reviewer,
            )
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "VALID_INPUT_ONLY_NOT_PRODUCTION_APPROVAL",
        "kind": args.kind, "reviewer": args.reviewer,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        **stats,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
