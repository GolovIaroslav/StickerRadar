from __future__ import annotations

import sqlite3


def test_failed_pipeline_stages_requeue_without_resetting_success(monkeypatch):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE media_items (id INTEGER PRIMARY KEY, download_status TEXT, preview_status TEXT, ocr_status TEXT, embed_status TEXT, updated_at TEXT)")
    conn.execute("INSERT INTO media_items VALUES (1, 'ok', 'failed', 'failed', 'failed', NULL)")
    conn.execute("INSERT INTO media_items VALUES (2, 'failed', 'pending', 'pending', 'pending', NULL)")
    conn.execute("INSERT INTO media_items VALUES (3, 'ok', 'ok', 'ok', 'ok', NULL)")
    monkeypatch.setattr(db, "get_conn", lambda: conn)

    assert db.requeue_failed_pipeline_items() == {
        'download': 1, 'preview': 1, 'ocr': 1, 'embed': 1,
    }
    assert conn.execute("SELECT download_status, preview_status, ocr_status, embed_status FROM media_items WHERE id=1").fetchone() == ('ok', 'pending', 'pending', 'pending')
    assert conn.execute("SELECT download_status, preview_status, ocr_status, embed_status FROM media_items WHERE id=3").fetchone() == ('ok', 'ok', 'ok', 'ok')
    assert db.requeue_failed_pipeline_items() == dict.fromkeys(('download', 'preview', 'ocr', 'embed'), 0)
