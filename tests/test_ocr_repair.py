from __future__ import annotations

from pathlib import Path


def test_ocr_rescue_is_read_only_by_default_and_preserves_image_vectors(monkeypatch, tmp_path, capsys):
    from app import config, db, ocr_repair, shadow_ocr

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "library.sqlite")
    conn = db.get_conn()

    def seed(doc: str, original: str, score: float) -> tuple[int, Path]:
        mid = db.upsert_media_item(
            tg_document_id=doc, access_hash="hash", file_reference=b"ref",
            media_kind="sticker", sticker_format="static", mime_type="image/webp",
            file_ext=".webp", emoji=None, set_id=None, set_access_hash=None,
            set_short_name=None, set_title=None,
        )
        image = tmp_path / f"{doc}.webp"
        image.write_bytes(b"worker-is-mocked")
        conn.execute(
            """UPDATE media_items SET local_path=?, ocr_status='ok',
               ocr_text=?, download_status='ok' WHERE id=?""",
            (str(image), original, mid),
        )
        return mid, image

    accepted, good_img = seed("good", "", 0.92)
    rejected, bad_img = seed("bad", "", 0.20)
    untouched, _ = seed("existing", "уже есть", 0.92)
    conn.commit()
    conn.execute("INSERT INTO media_frames(media_id,frame_index,frame_pos,preview_path) VALUES (?,0,0.5,?)",
                 (accepted, str(tmp_path / "missing-frame.png")))
    frame_id = conn.execute("SELECT id FROM media_frames WHERE media_id=?", (accepted,)).fetchone()[0]
    conn.execute("INSERT INTO frame_embeddings(frame_id,model_name,dim,vector) VALUES (?,'siglip2',2,?)",
                 (frame_id, b"\x00" * 8))
    conn.commit()

    def fake_worker(paths):
        assert set(paths) == {good_img.resolve(), bad_img.resolve()}
        return [
            shadow_ocr.ShadowOCRResult(path, "текст найден", [], [0.92])
            if path == good_img.resolve()
            else shadow_ocr.ShadowOCRResult(path, "случайный мусор", [], [0.20])
            for path in paths
        ]

    monkeypatch.setattr(ocr_repair, "run_ppocr_worker", fake_worker)
    report = ocr_repair.repair_empty_ocr(limit=20)
    assert (report["processed"], report["accepted"], report["applied"]) == (2, 1, 0)
    assert conn.execute("SELECT ocr_text FROM media_items WHERE id=?", (accepted,)).fetchone()[0] == ""

    report = ocr_repair.repair_empty_ocr(limit=20, apply=True)
    assert report["applied"] == 1
    guidance = capsys.readouterr().out
    assert "sync --ocr-text-embed" in guidance
    assert "sync --text-embed-backfill" in guidance
    restored = conn.execute(
        "SELECT ocr_text,ocr_backend FROM media_items WHERE id=?", (accepted,)
    ).fetchone()
    assert tuple(restored) == ("текст найден", "ppocrv5-eslav")
    assert conn.execute("SELECT ocr_text FROM media_items WHERE id=?", (rejected,)).fetchone()[0] == ""
    assert conn.execute("SELECT ocr_text FROM media_items WHERE id=?", (untouched,)).fetchone()[0] == "уже есть"
    assert conn.execute("SELECT COUNT(*) FROM frame_embeddings").fetchone()[0] == 1
    db.close()
