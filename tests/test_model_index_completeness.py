from __future__ import annotations

import sqlite3


def test_model_progress_counts_complete_media_not_frames(monkeypatch):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
            id INTEGER PRIMARY KEY, download_status TEXT, preview_status TEXT
        );
        CREATE TABLE media_frames (
            id INTEGER PRIMARY KEY, media_id INTEGER
        );
        CREATE TABLE frame_embeddings (
            frame_id INTEGER, model_name TEXT, PRIMARY KEY (frame_id,model_name)
        );
        INSERT INTO media_items VALUES
            (1,'ok','ok'),(2,'ok','ok'),(3,'ok','failed');
        INSERT INTO media_frames VALUES (11,1),(12,1),(21,2);
        INSERT INTO frame_embeddings VALUES
            (11,'gemma'),(12,'gemma'),(21,'siglip');
    """)
    conn.executescript("""
        CREATE TABLE media_text_embeddings (
          media_id INTEGER, model_name TEXT, source_text TEXT
        );
        ALTER TABLE media_items ADD COLUMN ocr_status TEXT DEFAULT 'pending';
        ALTER TABLE media_items ADD COLUMN ocr_text TEXT DEFAULT '';
    """)
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    assert db.model_index_progress("gemma") == (1, 2)
    assert db.model_index_progress("siglip") == (1, 2)
    conn.close()


def test_model_switch_requeues_item_with_one_missing_frame_vector(monkeypatch, tmp_path):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (id INTEGER PRIMARY KEY, local_path TEXT,
          download_status TEXT, preview_status TEXT, embed_status TEXT, updated_at TEXT);
        CREATE TABLE media_frames (id INTEGER PRIMARY KEY, media_id INTEGER, preview_path TEXT);
        CREATE TABLE frame_embeddings (frame_id INTEGER PRIMARY KEY, model_name TEXT);
        INSERT INTO media_items VALUES (1, NULL, 'ok', 'ok', 'ok', NULL);
        INSERT INTO media_frames VALUES (10, 1, 'dummy');
        INSERT INTO media_frames VALUES (11, 1, 'dummy');
        INSERT INTO frame_embeddings VALUES (10, 'new-model');
        INSERT INTO frame_embeddings VALUES (11, 'old-model');
    """)
    conn.executescript("""
        CREATE TABLE media_text_embeddings (
          media_id INTEGER, model_name TEXT, source_text TEXT
        );
        ALTER TABLE media_items ADD COLUMN ocr_status TEXT DEFAULT 'pending';
        ALTER TABLE media_items ADD COLUMN ocr_text TEXT DEFAULT '';
    """)
    source = tmp_path / 'sticker.webp'
    source.write_bytes(b'not downloaded; only existence is relevant')
    conn.execute("UPDATE media_items SET local_path=? WHERE id=1", (str(source),))
    monkeypatch.setattr(db, "get_conn", lambda: conn)

    assert db.mark_items_for_model('new-model') == 1
    row = conn.execute('SELECT download_status, preview_status, embed_status FROM media_items').fetchone()
    assert tuple(row) == ('ok', 'pending', 'pending')
