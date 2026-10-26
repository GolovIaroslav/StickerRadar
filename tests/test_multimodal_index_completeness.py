from __future__ import annotations


def test_missing_and_stale_ocr_vectors_are_requeued(monkeypatch, tmp_path):
    from app import config, db
    from scripts.backfill_embeddings import _remaining

    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "multimodal.sqlite")
    model = "google/embeddinggemma-2-gguf"
    media_id = db.upsert_media_item(
        tg_document_id="video-with-long-ocr", access_hash="a",
        file_reference=b"ref", media_kind="sticker", sticker_format="video",
        mime_type="video/webm", file_ext=".webm", emoji=None,
        set_id=None, set_access_hash=None, set_short_name=None, set_title=None,
    )
    path = tmp_path / "source.webm"
    path.write_bytes(b"media source")
    preview = tmp_path / "frame.png"
    preview.write_bytes(b"preview")
    frame_id = db.upsert_frame(
        media_id=media_id, frame_index=0, frame_pos=0.5,
        preview_path=str(preview), width=256, height=256,
    )
    db.upsert_frame_embedding(
        frame_id=frame_id, model_name=model, dim=2,
        vector_bytes=b"12345678",
    )
    conn = db.get_conn()
    conn.execute(
        "UPDATE media_items SET download_status='ok',preview_status='ok',"
        "embed_status='failed',ocr_status='ok',ocr_text='длинная надпись',"
        "local_path=? WHERE id=?", (str(path), media_id),
    )
    conn.commit()
    # A failed caption must not be considered complete just because its
    # image vectors were already saved in the previous attempt.
    assert _remaining(model) == 1
    assert db.model_index_progress(model) == (0, 1)
    assert db.mark_items_for_model(model, limit=1) == 1
    assert conn.execute(
        "SELECT embed_status FROM media_items WHERE id=?", (media_id,)
    ).fetchone()[0] == "pending"

    db.upsert_media_text_embedding(
        media_id=media_id, model_name=model, dim=2,
        vector_bytes=b"12345678", source_text="длинная надпись",
    )
    assert _remaining(model) == 0
    assert db.model_index_progress(model) == (1, 1)

    # OCR changed; previous text vector is now stale.
    conn.execute(
        "UPDATE media_items SET ocr_text='другая надпись' WHERE id=?",
        (media_id,),
    )
    conn.commit()
    assert _remaining(model) == 1
    assert db.model_index_progress(model) == (0, 1)
    db.close()
