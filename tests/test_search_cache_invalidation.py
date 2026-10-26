from __future__ import annotations

import sqlite3

import numpy as np


def test_search_cache_refreshes_after_same_count_vector_update(monkeypatch):
    from app import db, search

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
            id INTEGER PRIMARY KEY, tg_document_id TEXT, media_kind TEXT,
            sticker_format TEXT, local_path TEXT, bot_file_id TEXT,
            bot_send_method TEXT, bot_cache_status TEXT, set_short_name TEXT,
            set_title TEXT, emoji TEXT, is_installed INTEGER, is_saved_gif INTEGER,
            is_favorite INTEGER, is_recent INTEGER,
            ocr_text TEXT, embed_status TEXT
        );
        CREATE TABLE media_frames (id INTEGER PRIMARY KEY, media_id INTEGER, frame_index INTEGER);
        CREATE TABLE frame_embeddings (frame_id INTEGER, model_name TEXT, vector BLOB, dim INTEGER);
        CREATE TABLE media_text_embeddings (media_id INTEGER, model_name TEXT, vector BLOB, dim INTEGER);
        INSERT INTO media_items (id, tg_document_id, media_kind, embed_status) VALUES (1, 'a', 'sticker', 'ok');
        INSERT INTO media_frames VALUES (1, 1, 0);
    """)
    conn.execute("INSERT INTO frame_embeddings VALUES (1, 'test', ?, 2)", (np.array([1, 0], dtype=np.float32).tobytes(),))
    conn.commit()
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    search.invalidate_cache()
    first = search._load('test')
    assert first.vecs.tolist() == [[1.0, 0.0]]
    assert search._load('test') is first

    conn.execute("UPDATE frame_embeddings SET vector=? WHERE frame_id=1", (np.array([0, 1], dtype=np.float32).tobytes(),))
    conn.commit()
    refreshed = search._load('test')
    assert refreshed is not first
    assert refreshed.vecs.tolist() == [[0.0, 1.0]]
    search.invalidate_cache()
