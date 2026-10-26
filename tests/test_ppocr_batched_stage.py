from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.parametrize("item_count", [2, 61])
def test_ppocr_stage_batches_frames_and_records_provenance(monkeypatch, tmp_path, item_count):
    from app import config, db, scanner, shadow_ocr

    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "library.sqlite")
    conn = db.get_conn()
    ids = []
    for i in range(1, item_count + 1):
        media_id = db.upsert_media_item(
            tg_document_id=str(i), access_hash="hash", file_reference=b"ref",
            media_kind="sticker", sticker_format="static",
            mime_type="image/webp", file_ext=".webp", emoji=None,
            set_id=None, set_access_hash=None,
            set_short_name=None, set_title=None,
        )
        conn.execute(
            "UPDATE media_items SET download_status='ok', preview_status='ok' WHERE id=?",
            (media_id,),
        )
        image = tmp_path / f"{i}.png"
        image.write_bytes(b"dummy frame")
        db.upsert_frame(
            media_id=media_id, frame_index=0, frame_pos=0.5,
            preview_path=str(image), width=128, height=128,
        )
        ids.append(media_id)
    conn.commit()

    requests = []

    def fake_worker(paths):
        requests.append([path.name for path in paths])
        return [
            shadow_ocr.ShadowOCRResult(
                Path(path).resolve(), "Помогите!", [], [0.92],
            )
            for path in paths
        ]

    monkeypatch.setattr(shadow_ocr, "run_ppocr_worker", fake_worker)
    # The scanner imports the function lazily from shadow_ocr.
    scanner._run_ppocr_stage(None)
    expected_names = [f"{i}.png" for i in range(1, item_count + 1)]
    assert requests == [expected_names[i:i + 60] for i in range(0, item_count, 60)]
    for media_id in ids:
        row = conn.execute(
            "SELECT ocr_status,ocr_text,ocr_backend FROM media_items WHERE id=?",
            (media_id,),
        ).fetchone()
        assert tuple(row) == ("ok", "помогите", "ppocrv5-eslav")
        frame = conn.execute(
            "SELECT backend,confidence FROM frame_ocr "
            "WHERE frame_id=(SELECT id FROM media_frames WHERE media_id=?)",
            (media_id,),
        ).fetchone()
        assert frame["backend"] == "ppocrv5-eslav"
        assert frame["confidence"] == 0.92
    db.close()
