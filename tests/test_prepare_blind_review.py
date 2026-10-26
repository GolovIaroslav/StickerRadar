"""Review packet remains blind, source-disjoint, with no assistant-made labels."""
from __future__ import annotations

import json

from scripts.prepare_blind_review import (
    PRIOR_FILES,
    STRATA,
    blank_card,
    category,
    prior_targets,
    select_rows,
)


def row(mid, kind="sticker", fmt="static", ocr="", backend=None, path="/tmp/x"):
    return {
        "id": mid, "media_kind": kind, "sticker_format": fmt,
        "is_installed": 1, "is_favorite": 0, "is_recent": 0, "is_saved_gif": 1,
        "ocr_text": ocr, "ocr_backend": backend, "local_path": path,
    }


def test_classification_only_uses_hidden_sampling_fields():
    assert category(row(1, ocr="meow")) == "static_ocr"
    assert category(row(1)) == "static_blank"
    assert category(row(1, backend="manual-reviewed", ocr="cat")) is None
    assert category(row(1, fmt="video")) == "video"
    assert category(row(1, fmt="animated")) == "tgs"
    assert category(row(1, kind="gif", fmt=None)) == "gif"
    inactive = row(5)
    inactive.update(is_installed=0, is_recent=0, is_favorite=0)
    assert category(inactive) is None


def test_review_entries_never_contain_answer_or_media_id():
    item = {"blind_code": "M-001-1234", "id": 1,
            "source_path": "/secret", "ocr_text": "Assistant-only text"}
    card = blank_card(item)
    assert card["text_present"] is None
    assert card["visible_text_exact"] == ""
    assert card["query_en"] == card["query_ru"] == ""
    assert card["emotion"] == ""
    for private_key in ("id", "source_path", "ocr_text", "private_category"):
        assert private_key not in card
    assert card["image"].endswith("/M-001-1234.png")


def test_selection_deterministic_and_disjoint(tmp_path):
    from PIL import Image

    img = tmp_path / "image.webp"
    Image.new("RGB", (8, 8)).save(img)
    rows = []
    mid = 1
    for kind, needed in STRATA.items():
        for _ in range(needed + 2):
            params = {"static_ocr": ("sticker", "static", "hello"),
                      "static_blank": ("sticker", "static", ""),
                      "video": ("sticker", "video", ""),
                      "tgs": ("sticker", "animated", ""),
                      "gif": ("gif", None, "")}
            media, fmt, ocr = params[kind]
            rows.append(row(mid, kind=media, fmt=fmt, ocr=ocr, path=str(img)))
            mid += 1
    a = select_rows(rows, set())
    b = select_rows(rows, set())
    assert a == b
    assert len(a) == sum(STRATA.values())
    assert len({x["id"] for x in a}) == len(a)
    assert len({x["blind_code"] for x in a}) == len(a)
    assert all(x["source_sha256"] for x in a)
    disjoint = select_rows(rows, {a[0]["id"]})
    assert a[0]["id"] not in {x["id"] for x in disjoint}


def test_prior_sources_include_previous_caption_candidates(tmp_path):
    for relative in PRIOR_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith("/manifest.json"):
            payload = {"candidates": {"999": {}},
                       "queries": [{"target_id": 998}]}
        elif relative.endswith("visual-reference-assistant.json") or relative.endswith(
            "validation-selection.json"
        ):
            payload = {"items": [{"id": 101}]} if relative.endswith(
                "visual-reference-assistant.json"
            ) else {"items": [{"id": 102}]}
        else:
            payload = [{"id": 100}]
        path.write_text(json.dumps(payload), encoding="utf-8")
    excluded, fingerprints = prior_targets(tmp_path)
    assert {998, 999, 101, 102, 100} <= excluded
    assert len(fingerprints) == len(PRIOR_FILES)
