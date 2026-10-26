from __future__ import annotations


def test_regenerated_preview_preserves_other_models_vectors(monkeypatch, tmp_path):
    from app import config, db, preview

    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "index.sqlite")
    mid = db.upsert_media_item(
        tg_document_id="original", access_hash="a", file_reference=b"r",
        media_kind="sticker", sticker_format="static",
        mime_type="image/webp", file_ext=".webp", emoji=None,
        set_id=None, set_access_hash=None,
        set_short_name=None, set_title=None,
    )
    source = tmp_path / "sticker.webp"
    source.write_bytes(b"existing source")
    conn = db.get_conn()
    conn.execute(
        "UPDATE media_items SET download_status='ok', local_path=? WHERE id=?",
        (str(source), mid),
    )
    frame = tmp_path / "preview.png"
    frame.write_bytes(b"original image")
    fid = db.upsert_frame(
        media_id=mid, frame_index=0, frame_pos=0.0,
        preview_path=str(frame), width=32, height=32,
    )
    original_vector = bytes(range(16))
    db.upsert_frame_embedding(
        frame_id=fid, model_name="siglip2",
        dim=4, vector_bytes=original_vector,
    )
    stale_id = db.upsert_frame(
        media_id=mid, frame_index=1, frame_pos=0.5,
        preview_path=str(tmp_path / "obsolete.png"),
        width=32, height=32,
    )
    db.upsert_frame_embedding(
        frame_id=stale_id, model_name="siglip2",
        dim=4, vector_bytes=original_vector,
    )
    db.mark_preview_ok(mid)
    db.mark_embed_ok(mid)
    frame.unlink()
    assert db.mark_items_for_model("embeddinggemma2") == 1

    refreshed = tmp_path / "refreshed.png"
    refreshed.write_bytes(b"regenerated")
    monkeypatch.setattr(preview, "_extract_webp", lambda _row: [(0.0, refreshed)])
    monkeypatch.setattr(preview, "_img_size", lambda _path: (32, 32))
    row = conn.execute("SELECT * FROM media_items WHERE id=?", (mid,)).fetchone()
    preview.extract_previews(row, "ffmpeg")

    actual = conn.execute(
        "SELECT mf.id, fe.vector FROM media_frames mf "
        "JOIN frame_embeddings fe ON fe.frame_id=mf.id "
        "WHERE mf.media_id=? AND fe.model_name='siglip2'", (mid,)
    ).fetchone()
    assert actual is not None
    assert (actual["id"], actual["vector"]) == (fid, original_vector)
    assert conn.execute(
        "SELECT COUNT(*) FROM media_frames WHERE media_id=?", (mid,)
    ).fetchone()[0] == 1
    assert conn.execute(
        "SELECT preview_status FROM media_items WHERE id=?", (mid,)
    ).fetchone()[0] == "ok"
    db.close()
