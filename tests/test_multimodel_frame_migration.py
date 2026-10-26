from __future__ import annotations


def test_legacy_frame_vectors_survive_schema_upgrade(monkeypatch, tmp_path):
    from app import config, db

    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "legacy-frame.sqlite")
    conn = db.get_conn()
    conn.execute(
        "INSERT INTO media_items(tg_document_id,media_kind) VALUES (?,?)",
        ("legacy-frame", "sticker"),
    )
    media_id = conn.execute("SELECT id FROM media_items").fetchone()[0]
    conn.execute(
        "INSERT INTO media_frames(media_id,frame_index,frame_pos,preview_path)"
        " VALUES (?,?,?,?)",
        (media_id, 0, 0.0, "/tmp/legacy-frame.png"),
    )
    frame_id = conn.execute("SELECT id FROM media_frames").fetchone()[0]
    conn.executescript(
        """DROP TABLE frame_embeddings;
           CREATE TABLE frame_embeddings(
             frame_id INTEGER PRIMARY KEY REFERENCES media_frames(id) ON DELETE CASCADE,
             model_name TEXT NOT NULL, dim INTEGER NOT NULL, vector BLOB NOT NULL,
             created_at TEXT DEFAULT CURRENT_TIMESTAMP
           );"""
    )
    original = b"\x00\x00\x80?\x00\x00\x00\x00"
    conn.execute(
        "INSERT INTO frame_embeddings(frame_id,model_name,dim,vector) VALUES (?,?,?,?)",
        (frame_id, "siglip2", 2, original),
    )
    conn.commit()
    db.close()

    migrated = db.get_conn()
    row = migrated.execute(
        "SELECT model_name,dim,vector FROM frame_embeddings"
    ).fetchone()
    assert tuple(row) == ("siglip2", 2, original)
    db.upsert_frame_embedding(
        frame_id=frame_id,
        model_name="embeddinggemma2", dim=2, vector_bytes=original,
    )
    names = {
        r[0] for r in migrated.execute(
            "SELECT model_name FROM frame_embeddings WHERE frame_id=?", (frame_id,)
        )
    }
    assert names == {"siglip2", "embeddinggemma2"}
    db.close()
