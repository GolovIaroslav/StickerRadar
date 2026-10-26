from __future__ import annotations

import sqlite3

import pytest

from scripts.refresh_legacy_ocr import _verify_refreshed_text


def test_ocr_migration_catches_missing_or_stale_text_embeddings():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
          id INTEGER PRIMARY KEY, ocr_backend TEXT, ocr_text TEXT
        );
        CREATE TABLE media_text_embeddings (
          media_id INTEGER, model_name TEXT, source_text TEXT
        );
        INSERT INTO media_items VALUES (7,'ppocrv5-eslav','новый текст');
    """)
    rows = [{"id": 7}]
    with pytest.raises(RuntimeError, match="Missing or stale"):
        _verify_refreshed_text(conn, rows, ["qwen"])
    conn.execute("INSERT INTO media_text_embeddings VALUES (7,'qwen','старый текст')")
    with pytest.raises(RuntimeError, match="Missing or stale"):
        _verify_refreshed_text(conn, rows, ["qwen"])
    conn.execute("UPDATE media_text_embeddings SET source_text='новый текст'")
    _verify_refreshed_text(conn, rows, ["qwen"])
    conn.close()
