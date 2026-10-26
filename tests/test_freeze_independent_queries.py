"""A query manifest cannot be frozen until every blinded author submission is complete."""
from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.eval_vlm_caption_shadow import hash_file
from scripts.freeze_independent_queries import prepare, validate_forms


def fixtures(folder: Path):
    images = folder / "images"
    images.mkdir(parents=True)
    rows = []
    entries = []
    for i in range(1, 33):
        code = f"M-{i:03d}-abcdef01"
        path = images / (code + ".png")
        path.write_bytes(f"synthetic-image-{i}".encode())
        rows.append({
            "id": i,
            "private_category": "gif" if i > 24 else "static_ocr",
            "blind_code": code,
            "image_sha256": hash_file(path),
        })
        entries.append({
            "code": code, "image": f"images/{code}.png",
            "text_present": i <= 24, "visible_text_exact": "",
            "secondary_text_exact": "", "visual_description": "Visible drawing",
            "emotion": "uncertain", "conversational_intent": "",
            "query_ru": f"человеческий запрос {i}",
            "query_en": f"human query {i}",
            "readability": None, "notes": "",
        })
    selected = {"stage": "PRIVATE_MAPPING_NOT_FOR_REVIEWER",
                "snapshot_sha256": "synthetic", "rows": rows}
    a = {"stage": "HUMAN_LABELS_EMPTY", "reviewer": "A",
         "entries": deepcopy(entries)}
    b = {"stage": "HUMAN_LABELS_EMPTY", "reviewer": "B",
         "entries": list(reversed(deepcopy(entries)))}
    return selected, a, b


def test_complete_image_queries_no_search_ran(tmp_path):
    selection, a, b = fixtures(tmp_path)
    cases, summary = validate_forms(selection, a, b, tmp_path)
    assert summary["queries_per_reviewer"] == 64
    assert len(cases) == 128
    assert len({case["target_id"] for case in cases}) == 32
    assert {case["lang"] for case in cases} == {"ru", "en"}
    assert {case["reviewer"] for case in cases} == {"A", "B"}
    assert "target_id" not in a["entries"][0]
    assert {case["stratum"] for case in cases} == {"gif", "static_ocr"}


@pytest.mark.parametrize("problem", [
    "blank", "missing", "duplicate", "image", "bool", "readability", "fields",
    "wrong_stage", "tampered_preview", "caption_empty",
])
def test_fails_closed_on_unreviewed_or_corrupt_forms(tmp_path, problem):
    selection, a, b = fixtures(tmp_path)
    if problem == "blank":
        a["entries"][0]["query_en"] = ""
    if problem == "missing":
        b["entries"].pop()
    if problem == "duplicate":
        b["entries"][1] = b["entries"][0]
    if problem == "image":
        a["entries"][0]["image"] = "images/other.png"
    if problem == "bool":
        a["entries"][0]["text_present"] = "true"
    if problem == "readability":
        b["entries"][0]["readability"] = True
    if problem == "fields":
        b["entries"][0]["assistant_target_id"] = 20
    if problem == "wrong_stage":
        a["stage"] = "model_human_data"
    if problem == "tampered_preview":
        (tmp_path / "images" / (selection["rows"][0]["blind_code"] + ".png")).write_bytes(
            b"different"
        )
    if problem == "caption_empty":
        b["entries"][0]["visual_description"] = " "
    with pytest.raises(ValueError):
        validate_forms(selection, a, b, tmp_path)


def test_prepare_binds_snapshot_and_source_hashes(tmp_path):
    selection, a, b = fixtures(tmp_path)
    snapshot = tmp_path / "snapshot.sqlite"
    with sqlite3.connect(snapshot) as conn:
        conn.execute(
            "CREATE TABLE media_items (id INTEGER PRIMARY KEY, media_kind TEXT,"
            "is_installed INTEGER,is_favorite INTEGER,is_recent INTEGER,is_saved_gif INTEGER)"
        )
        conn.executemany(
            "INSERT INTO media_items VALUES(?,?,?,?,?,?)",
            [(i, "gif" if i > 24 else "sticker", 1 if i <= 24 else 0, 0, 0,
              1 if i > 24 else 0) for i in range(1, 33)]
        )
    selection["snapshot_sha256"] = hash_file(snapshot)
    file_a, file_b, private = [
        tmp_path / item for item in ("review_a.json", "review_b.json", "selection_PRIVATE.json")
    ]
    file_a.write_text(json.dumps(a), encoding="utf-8")
    file_b.write_text(json.dumps(b), encoding="utf-8")
    private.write_text(json.dumps(selection), encoding="utf-8")
    out = tmp_path / "frozen_queries.json"
    frozen = prepare(private, snapshot, file_a, file_b, out)
    assert frozen["status"] == "FROZEN_SELF_REPORTED_HUMAN_QUERIES_NOT_VERIFIED"
    assert frozen["selection_sha256"] == hash_file(private)
    assert frozen["form_a_sha256"] == hash_file(file_a)
    assert frozen["form_b_sha256"] == hash_file(file_b)
    assert len(frozen["query_rows"]) == 128
    assert not out.exists()  # Pure preparation must not mutate output
    # Even if all forms are full, a changed reference snapshot is rejected.
    selection["snapshot_sha256"] = "wrong"
    private.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot hash"):
        prepare(private, snapshot, file_a, file_b, out)
