from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import refresh_legacy_ocr as migration


def test_legacy_ocr_candidates_skip_new_and_already_observed():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
          id INTEGER PRIMARY KEY, download_status TEXT, preview_status TEXT,
          ocr_status TEXT, ocr_backend TEXT
        );
        CREATE TABLE ocr_shadow (media_id INTEGER, backend TEXT);
        INSERT INTO media_items VALUES
          (1,'ok','ok','ok','glm-ocr'),
          (2,'ok','ok','ok','glm-ocr'),
          (3,'ok','ok','ok','ppocrv5-eslav'),
          (4,'ok','failed','ok','glm-ocr');
    """)
    assert [row["id"] for row in migration._candidates(conn, 10)] == [1, 2]
    conn.execute(
        "INSERT INTO ocr_shadow VALUES (?,?)", (1, migration._OBSERVATION)
    )
    assert [row["id"] for row in migration._candidates(conn, 10)] == [2]
    assert migration._remaining(conn) == 1
    conn.close()


def test_legacy_ocr_promotion_never_discards_nonempty_old_text_for_empty_result():
    assert migration._promote("старый текст", "", []) is False
    assert migration._promote("", "", []) is True
    assert migration._promote("", "разговаривай без матов", [0.91]) is True
    assert migration._promote("старый", "неясно", [0.12]) is False


@pytest.fixture
def legacy_media(monkeypatch, tmp_path):
    from app import config, db

    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ocr.sqlite")
    media_id = db.upsert_media_item(
        tg_document_id="legacy", access_hash="a", file_reference=b"ref",
        media_kind="sticker", sticker_format="static",
        mime_type="image/webp", file_ext=".webp", emoji=None,
        set_id=None, set_access_hash=None,
        set_short_name=None, set_title=None,
    )
    preview_path = tmp_path / "frame.png"
    preview_path.write_bytes(b"test frame")
    fid = db.upsert_frame(
        media_id=media_id, frame_index=0, frame_pos=0.0,
        preview_path=str(preview_path), width=128, height=128,
    )
    db.upsert_frame_embedding(
        frame_id=fid, model_name="google/embeddinggemma-2-gguf",
        dim=2, vector_bytes=b"12345678",
    )
    db.upsert_media_text_embedding(
        media_id=media_id, model_name="qwen3-embedding-0.6b-q8",
        dim=2, vector_bytes=b"12345678", source_text="разгвашивай",
    )
    conn = db.get_conn()
    conn.execute(
        "UPDATE media_items SET download_status='ok',preview_status='ok',"
        "ocr_status='ok',ocr_backend='glm-ocr',ocr_text='разгвашивай'"
        " WHERE id=?", (media_id,),
    )
    conn.commit()
    monkeypatch.setattr(migration.preview, "delete_previews", lambda _mid: 0)
    row = conn.execute("SELECT * FROM media_items WHERE id=?", (media_id,)).fetchone()
    yield conn, row, fid, preview_path
    db.close()


def test_migration_promotes_ppocr_but_preserves_previous_caption(
    monkeypatch, legacy_media,
):
    from app.shadow_ocr import ShadowOCRResult

    conn, row, fid, path = legacy_media
    new_text = "Разговаривай без матов дуралей"
    monkeypatch.setattr(
        migration, "run_ppocr_worker",
        lambda paths: [ShadowOCRResult(Path(paths[0]).resolve(), new_text, [], [0.94])],
    )
    result = migration._process_batch(conn, [row], "ffmpeg")
    assert result == {"selected": 1, "promoted": 1, "retained": 0}
    current = conn.execute(
        "SELECT ocr_text,ocr_backend FROM media_items WHERE id=?", (row["id"],)
    ).fetchone()
    assert current["ocr_text"] == "разговаривай без матов дуралей"
    assert current["ocr_backend"] == "ppocrv5-eslav"
    old = conn.execute(
        "SELECT text FROM ocr_shadow WHERE media_id=? AND backend=?",
        (row["id"], migration._OLD_CAPTION),
    ).fetchone()[0]
    assert old == "разгвашивай"
    assert conn.execute(
        "SELECT COUNT(*) FROM media_text_embeddings WHERE media_id=?",
        (row["id"],),
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM frame_embeddings WHERE frame_id=?", (fid,)
    ).fetchone()[0] == 1


def test_migration_retains_old_caption_when_ppocr_detects_nothing(
    monkeypatch, legacy_media,
):
    from app.shadow_ocr import ShadowOCRResult

    conn, row, _fid, path = legacy_media
    monkeypatch.setattr(
        migration, "run_ppocr_worker",
        lambda paths: [ShadowOCRResult(Path(paths[0]).resolve(), "", [], [])],
    )
    result = migration._process_batch(conn, [row], "ffmpeg")
    assert result == {"selected": 1, "promoted": 0, "retained": 1}
    assert conn.execute(
        "SELECT ocr_text FROM media_items WHERE id=?", (row["id"],)
    ).fetchone()[0] == "разгвашивай"
    assert migration._remaining(conn) == 0


def test_migration_skips_failed_ocr_frame_without_losing_old_caption(
    monkeypatch, legacy_media,
):
    from app.shadow_ocr import ShadowOCRResult

    conn, row, fid, path = legacy_media
    monkeypatch.setattr(
        migration, "run_ppocr_worker",
        lambda paths: [
            ShadowOCRResult(Path(paths[0]).resolve(), "", [], [], "frame failed"),
        ],
    )
    stats = migration._process_batch(conn, [row], "ffmpeg")
    assert stats == {"selected": 1, "promoted": 0, "retained": 1}
    assert tuple(conn.execute(
        "SELECT ocr_text,ocr_backend FROM media_items WHERE id=?", (row["id"],)
    ).fetchone()) == ("разгвашивай", "glm-ocr")
    assert migration._remaining(conn) == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM frame_embeddings WHERE frame_id=?", (fid,),
    ).fetchone()[0] == 1


def test_migration_skips_unrenderable_source_but_preserves_image_index(
    monkeypatch, legacy_media,
):
    from app import db

    conn, row, frame_id, path = legacy_media
    path.unlink()
    monkeypatch.setattr(
        migration.preview, "extract_previews",
        lambda _row, _ffmpeg: db.mark_preview_failed(row["id"], "render failed"),
    )
    monkeypatch.setattr(migration, "run_ppocr_worker", lambda _paths: [])
    stats = migration._process_batch(conn, [row], "ffmpeg")
    assert stats == {"selected": 1, "promoted": 0, "retained": 1}
    assert tuple(conn.execute(
        "SELECT preview_status,ocr_text FROM media_items WHERE id=?", (row["id"],)
    ).fetchone()) == ("ok", "разгвашивай")
    assert conn.execute(
        "SELECT COUNT(*) FROM frame_embeddings WHERE frame_id=?", (frame_id,),
    ).fetchone()[0] == 1
    assert migration._remaining(conn) == 0
