from __future__ import annotations

import sqlite3

import pytest


@pytest.mark.asyncio
async def test_repeated_sync_preserves_index_and_discovers_new_stickers_and_gifs(
    monkeypatch, tmp_path,
):
    from app import config, db, scanner
    from app.tg_user import GifDoc, StickerDoc, StickerSetMeta

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(db._SCHEMA)
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)

    class FakeTelegram:
        stickers = ["sticker-old"]
        gifs = ["gif-old"]

        async def get_installed_sticker_sets(self):
            return [StickerSetMeta(1, 2, "pack", "Test pack", len(self.stickers))]

        async def get_sticker_set_documents(self, pack):
            return [
                StickerDoc(doc, "100", b"ref", "image/webp", ".webp", "static", "a", pack)
                for doc in self.stickers
            ]

        async def get_favorite_stickers(self):
            return []

        async def get_recent_stickers(self):
            return []

        async def get_saved_gifs(self):
            return [
                GifDoc(doc, "100", b"ref", "video/mp4", ".mp4")
                for doc in self.gifs
            ]

    telegram = FakeTelegram()
    await scanner._run_metadata_sync(None, client=telegram)
    assert conn.execute("SELECT COUNT(*) FROM media_items").fetchone()[0] == 2
    assert {r["tg_document_id"] for r in db.list_pending_downloads()} == {
        "sticker-old", "gif-old",
    }

    model = "fake-embedding-model"
    old_rows = conn.execute("SELECT id, tg_document_id FROM media_items").fetchall()
    for row in old_rows:
        media_id = row["id"]
        image = tmp_path / f"{media_id}.webp"
        image.write_bytes(b"not-a-real-image")
        conn.execute(
            """UPDATE media_items SET local_path=?, download_status='ok',
                      preview_status='ok', ocr_status='ok',
                      embed_status='ok', ocr_text='test caption' WHERE id=?""",
            (str(image), media_id),
        )
        cur = conn.execute(
            "INSERT INTO media_frames (media_id,frame_index,frame_pos,preview_path) "
            "VALUES (?,0,0,?)",
            (media_id, str(image)),
        )
        conn.execute(
            "INSERT INTO frame_embeddings (frame_id,model_name,dim,vector) VALUES (?,?,1,?)",
            (cur.lastrowid, model, b"x"),
        )
        conn.execute(
            "INSERT INTO media_text_embeddings "
            "(media_id,model_name,dim,vector,source_text) VALUES (?,?,1,?,?)",
            (media_id, model, b"x", "test caption"),
        )
    conn.commit()
    assert db.mark_items_for_model(model) == 0

    await scanner._run_metadata_sync(None, client=telegram)
    assert conn.execute("SELECT COUNT(*) FROM media_items").fetchone()[0] == 2
    assert db.list_pending_downloads() == []
    assert db.list_pending_embeddings() == []
    assert db.mark_items_for_model(model) == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM media_items WHERE embed_status='ok'"
    ).fetchone()[0] == 2

    telegram.stickers.append("sticker-new")
    telegram.gifs.append("gif-new")
    await scanner._run_metadata_sync(None, client=telegram)
    assert conn.execute("SELECT COUNT(*) FROM media_items").fetchone()[0] == 4
    assert {r["tg_document_id"] for r in db.list_pending_downloads()} == {
        "sticker-new", "gif-new",
    }
    assert db.mark_items_for_model(model) == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM media_items WHERE embed_status='ok'"
    ).fetchone()[0] == 2
    assert conn.execute(
        "SELECT is_installed FROM media_items WHERE tg_document_id='sticker-new'"
    ).fetchone()[0] == 1
    assert conn.execute(
        "SELECT is_saved_gif FROM media_items WHERE tg_document_id='gif-new'"
    ).fetchone()[0] == 1

    telegram.gifs.remove("gif-old")
    await scanner._run_metadata_sync(None, client=telegram)
    assert conn.execute(
        "SELECT is_saved_gif FROM media_items WHERE tg_document_id='gif-old'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT is_saved_gif FROM media_items WHERE tg_document_id='gif-new'"
    ).fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM media_items").fetchone()[0] == 4
    conn.close()

@pytest.mark.asyncio
async def test_sync_bot_command_runs_incremental_stages_and_reports_status(monkeypatch):
    import os
    from types import SimpleNamespace

    from app import bot, db, scanner, search

    events = []
    updates = []
    owner = 77
    monkeypatch.setattr(bot.config, "OWNER_USER_ID", owner)
    monkeypatch.setattr(bot.config, "OCR_ENABLED", True)
    monkeypatch.setattr(bot.config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(bot, "_acquire_sync_disk_lock", lambda: os.dup(1))
    monkeypatch.setattr(db, "requeue_failed_pipeline_items", lambda: events.append("retry"))
    monkeypatch.setattr(db, "mark_items_for_model", lambda *_: events.append("check-model"))
    monkeypatch.setattr(
        db, "get_status_counts",
        lambda: {"total": 4, "downloaded": 4, "previewed": 4,
                 "embedded": 4, "ocr": 4, "failed": 0},
    )

    async def metadata(*args, **kwargs):
        events.append("metadata")

    async def download(*args, **kwargs):
        events.append("download")

    monkeypatch.setattr(scanner, "_run_metadata_sync", metadata)
    monkeypatch.setattr(scanner, "_run_download", download)
    for name in ("preview", "ocr", "embed", "text_embed_backfill"):
        target = {
            "preview": "_run_preview",
            "ocr": "_run_ocr",
            "embed": "_run_embed",
            "text_embed_backfill": "_run_text_embed_backfill",
        }[name]
        monkeypatch.setattr(
            scanner, target, lambda *_args, _name=name: events.append(_name),
        )
    monkeypatch.setattr(search, "invalidate_cache", lambda: events.append("invalidate"))

    class Status:
        async def edit_text(self, text):
            updates.append(text)

    class Message:
        from_user = SimpleNamespace(id=owner)

        async def answer(self, text):
            updates.append(text)
            return Status()

    assert bot._owner_only(Message())
    assert not bot._sync_lock.locked()
    await bot.cmd_sync(Message(), bot=None, tg_client=object())
    assert events == [
        "retry", "metadata", "download", "check-model",
        "preview", "ocr", "embed", "text_embed_backfill", "invalidate",
    ], (updates, events)
    assert updates[0] == "Sync started…"
    assert "Sync complete." in updates[-1]
    assert "Total:    4" in updates[-1]
