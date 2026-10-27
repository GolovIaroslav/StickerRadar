from __future__ import annotations

import hashlib
import sqlite3


def test_saved_ppocr_shadow_is_read_only_and_prefers_newer_source(tmp_path, monkeypatch):
    from app import config, search

    path = tmp_path / "study.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE ocr_shadow (media_id INTEGER, backend TEXT, text TEXT)")
        conn.executemany(
            "INSERT INTO ocr_shadow VALUES (?, ?, ?)",
            [
                (17, "glm-ocr", "wrong"),
                (17, "ppocrv5-eslav-migration-v1", "old alternative"),
                (17, "ppocrv5-eslav", "clearer alternative"),
                (18, "glm-ocr", "not an eligible backend"),
            ],
        )
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(config, "DB_PATH", path)

    assert search._shadow_ocr_for_visual_candidates([17, 18]) == {
        17: "clearer alternative",
    }
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_absent_shadow_db_is_not_created(tmp_path, monkeypatch):
    from app import config, search

    path = tmp_path / "missing.sqlite"
    monkeypatch.setattr(config, "DB_PATH", path)
    assert search._shadow_ocr_for_visual_candidates([1]) == {}
    assert not path.exists()
