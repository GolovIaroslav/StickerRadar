"""Regression tests for the isolated, read-only reply catalog queue."""
import hashlib
import sqlite3
from pathlib import Path

import pytest

from scripts.build_reply_catalog_candidates import (
    _choose,
    category,
    distinct_text,
    export_entry,
    ocr_words,
    read_active,
    style_hints,
)


def row(tmp_path, mid, *, fmt="static", text="текст ответа", pack="pack1", kind="sticker"):
    filename = tmp_path / f"{mid}.{'mp4' if kind == 'gif' else 'webp'}"
    filename.write_bytes(b"existing original byte sequence")
    return {
        "id": mid, "media_kind": kind, "sticker_format": None if kind == "gif" else fmt,
        "ocr_text": text, "local_path": str(filename),
        "set_id": pack, "set_short_name": pack,
    }


def test_unicode_ocr_and_group(tmp_path):
    assert ocr_words("Фембои, LOL! Котёнок") == ["фембои", "lol", "котёнок"]
    assert category(row(tmp_path, 1, text="123456")) == "static:visual"
    assert category(row(tmp_path, 2, text="не")) == "static:visual"
    assert category(row(tmp_path, 3, text="иди нахуй")) == "static:text"
    assert category(row(tmp_path, 4, fmt="video", text="хуёво")) == "video:text"
    assert category(row(tmp_path, 5, kind="gif", text="hello")) == "gif:text"


def test_lexical_style_hints_only_and_pending(tmp_path):
    item = row(tmp_path, 1, text="труп и пошлые намёки на секс")
    assert style_hints(item["ocr_text"]) == ["dark", "lewd"]
    entry = export_entry(item)
    assert entry["style_hints_unverified"] == ["dark", "lewd"]
    assert entry["tag_status"] == "pending"
    assert entry["use_when"] == entry["avoid_when"] == entry["humor_mechanisms"] == []
    assert entry["human_reviewed"] is False


def test_profanity_is_not_mistaken_for_sexual_humor():
    assert style_hints("он такой долбоеб") == ["profanity"]
    assert style_hints("пиздец, это жесть") == ["profanity"]
    assert style_hints("пошлый секс и трах") == ["lewd"]
    assert style_hints("котёнок умер") == ["dark"]
    assert style_hints("спокойной ночи") == []
    assert style_hints("ты трус") == []
    assert style_hints("сильным женщинам трусы не нужны") == ["lewd"]


def test_repeated_animation_ocr_signature():
    assert distinct_text("иди нахуй иди нахуй иди нахуй") == "иди нахуй"
    assert distinct_text("котёнок умер") == "котёнок умер"
    assert distinct_text("ПОШЛАЯ шутка") == "пошлая шутка"


def test_deterministic_quotas_pack_balance_and_exclusions(tmp_path):
    data = [
        row(tmp_path, mid, text=f"шутка номер {mid}", pack=f"pack{mid % 6}")
        for mid in range(1, 100)
    ]
    first = _choose(data, {"static:text": 21}, seed=44, excludes={1, 2})
    second = _choose(data, {"static:text": 21}, seed=44, excludes={1, 2})
    assert [x["id"] for x in first] == [x["id"] for x in second]
    assert len(first) == 21
    assert not {x["id"] for x in first} & {1, 2}
    assert len({x["id"] for x in first}) == 21
    assert len({distinct_text(x["ocr_text"]) for x in first}) == 21


def test_duplicate_caption_not_selected_twice(tmp_path):
    data = [
        row(tmp_path, 1, text="ИДИ НАХУЙ", pack="pack1"),
        row(tmp_path, 2, text="иди нахуй", pack="pack2"),
        row(tmp_path, 3, text="другой вариант", pack="pack3"),
    ]
    selected = _choose(data, {"static:text": 2}, seed=1, excludes=set())
    assert len(selected) == 2
    assert sum(x["id"] in (1, 2) for x in selected) == 1


def test_missing_file_is_not_selected(tmp_path):
    data = [
        row(tmp_path, 1, text="один вариант"),
        row(tmp_path, 2, text="другой вариант"),
    ]
    Path(data[0]["local_path"]).unlink()
    selected = _choose(data, {"static:text": 1}, seed=99, excludes=set())
    assert [x["id"] for x in selected] == [2]


def test_read_active_never_mutates_sqlite(tmp_path):
    path = tmp_path / "original.db"
    c = sqlite3.connect(path)
    c.execute("""
        CREATE TABLE media_items (
          id INTEGER, media_kind TEXT, sticker_format TEXT,
          ocr_text TEXT, local_path TEXT, set_id TEXT,
          set_short_name TEXT, is_saved_gif INTEGER,
          is_installed INTEGER, is_favorite INTEGER, is_recent INTEGER
        )
    """)
    c.executemany(
        "INSERT INTO media_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "sticker", "static", "класс", "/fake/1.webp", "1", "1", 0, 1, 0, 0),
            (2, "sticker", "static", "класс", "/fake/2.webp", "1", "1", 0, 0, 0, 0),
            (3, "gif", None, "анимация", "/fake/3.mp4", None, None, 1, 0, 0, 0),
        ],
    )
    c.commit()
    c.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = read_active(path)
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    assert [x["id"] for x in rows] == [1, 3]
    assert before == after


def test_bad_group_or_not_enough_candidates_fails_loudly(tmp_path):
    data = [row(tmp_path, 1)]
    with pytest.raises(ValueError, match="Insufficient"):
        _choose(data, {"static:text": 2}, seed=0, excludes=set())
