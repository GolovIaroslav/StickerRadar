"""Freeze independent RU/EN image-elicited queries before running retrieval.

Neither search rankings nor previous assistant labels are read. The outputs
store self-reported human submissions, not proof of their authors' identity.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file

FIELDS = frozenset({
    "code", "image", "text_present", "visible_text_exact",
    "secondary_text_exact", "visual_description", "emotion",
    "conversational_intent", "query_ru", "query_en", "readability", "notes",
})


def validate_forms(selection: dict, form_a: dict, form_b: dict,
                   packet: Path) -> tuple[list[dict], dict]:
    if selection.get("stage") != "PRIVATE_MAPPING_NOT_FOR_REVIEWER":
        raise ValueError("Unrecognized private selection format")
    selected = selection.get("rows")
    if not isinstance(selected, list) or len(selected) != 32:
        raise ValueError("Expected the original 32 selected media")
    codes = {}
    for row in selected:
        code = row["blind_code"]
        if code in codes or int(row["id"]) in {item["id"] for item in codes.values()}:
            raise ValueError("Duplicate media in frozen selection")
        path = packet / "images" / (code + ".png")
        if not path.is_file() or hash_file(path) != row["image_sha256"]:
            raise ValueError(f"Altered or missing blind preview {code}")
        codes[code] = row

    output = []
    summary = {"entries_per_reviewer": 32, "queries_per_reviewer": 64}
    for reviewer, form in (("A", form_a), ("B", form_b)):
        if form.get("stage") != "HUMAN_LABELS_EMPTY" or form.get("reviewer") != reviewer:
            raise ValueError(f"Wrong review form schema for {reviewer}")
        items = form.get("entries")
        if not isinstance(items, list) or len(items) != 32:
            raise ValueError(f"Reviewer {reviewer}: expected 32 media entries")
        seen = set()
        for item in items:
            if not isinstance(item, dict) or set(item) != FIELDS:
                raise ValueError("Human form fields changed or incomplete")
            code = item["code"]
            if code not in codes or code in seen:
                raise ValueError(f"Unknown or duplicated media code {code}")
            seen.add(code)
            if item["image"] != f"images/{code}.png":
                raise ValueError("Private image path changed")
            present = item["text_present"]
            if present is not None and type(present) is not bool:
                raise ValueError("text_present must be true/false/null")
            readable = item["readability"]
            if readable is not None and (type(readable) is not int or readable not in range(4)):
                raise ValueError("readability must be 0..3 or null")
            for field in FIELDS - {"code", "image", "text_present", "readability"}:
                value = item[field]
                if not isinstance(value, str) or len(value) > 1000 or "\x00" in value:
                    raise ValueError(f"Invalid {field} in human form")
            if not item["query_ru"].strip() or not item["query_en"].strip():
                raise ValueError(f"Human RU and EN queries still missing for {code}")
            if not item["visual_description"].strip():
                raise ValueError(f"Human visual description missing for {code}")
            # Each query is created from the same displayed media, never from a search result.
            for lang in ("ru", "en"):
                output.append({
                    "reviewer": reviewer,
                    "lang": lang,
                    "query": item[f"query_{lang}"].strip(),
                    "target_id": int(codes[code]["id"]),
                    "blind_code": code,
                    "stratum": codes[code]["private_category"],
                })
        if seen != set(codes):
            raise ValueError(f"Incomplete review from {reviewer}")
    if len(output) != 128:
        raise ValueError("Expected 128 image-elicited queries")
    return output, summary


def prepare(selection_file: Path, snapshot: Path,
            review_a: Path, review_b: Path, output: Path) -> dict:
    if any(not p.is_file() for p in (selection_file, snapshot, review_a, review_b)):
        raise FileNotFoundError("Missing snapshot or submitted review")
    if output.exists() or output.parent != selection_file.parent:
        raise ValueError("Freeze output must be a new file in the private packet")
    if len({selection_file, snapshot, review_a, review_b, output}) != 5:
        raise ValueError("Query freeze paths must not overlap")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    if selection.get("snapshot_sha256") != hash_file(snapshot):
        raise ValueError("Private study snapshot hash mismatch")
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Snapshot integrity check failed")
        for row in selection["rows"]:
            record = conn.execute(
                "SELECT media_kind, is_installed, is_favorite, is_recent, is_saved_gif "
                "FROM media_items WHERE id=?", (row["id"],)
            ).fetchone()
            if record is None or not (
                (record[0] == "sticker" and any(record[1:4]))
                or (record[0] == "gif" and record[4])
            ):
                raise ValueError(f"Selected media is not active in snapshot: {row['id']}")
    queries, summary = validate_forms(
        selection,
        json.loads(review_a.read_text(encoding="utf-8")),
        json.loads(review_b.read_text(encoding="utf-8")),
        selection_file.parent,
    )
    return {
        "study": "independent-image-elicited-queries-v1",
        "status": "FROZEN_SELF_REPORTED_HUMAN_QUERIES_NOT_VERIFIED",
        "selection_sha256": hash_file(selection_file),
        "snapshot_sha256": hash_file(snapshot),
        "form_a_sha256": hash_file(review_a),
        "form_b_sha256": hash_file(review_b),
        "summary": summary,
        "query_rows": queries,
        "limitations": [
            "Reviewer identity and independence are not established by JSON",
            "Two queries per image were composed while the author saw the target",
            "Target retrieval is not multiple-positive relevance or precision",
            "Sample is stratified and non-random from one user's private library",
            "No search was run while preparing this freeze",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "snapshot", "review-a", "review-b", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paths = {
        name: getattr(args, name.replace("-", "_")).resolve()
        for name in ("selection", "snapshot", "review-a", "review-b", "output")
    }
    if Path(os.environ.get("DB_PATH", "")).resolve() != paths["snapshot"]:
        parser.error("DB_PATH must point to the immutable private SQLite snapshot")
    frozen = prepare(
        paths["selection"], paths["snapshot"],
        paths["review-a"], paths["review-b"], paths["output"]
    )
    path = paths["output"]
    with path.open("x", encoding="utf-8") as writer:
        json.dump(frozen, writer, ensure_ascii=False, indent=2)
        writer.write("\n")
    os.chmod(path, 0o600)
    print(json.dumps({
        "status": frozen["status"], "queries": len(frozen["query_rows"]),
        "output": str(path),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
