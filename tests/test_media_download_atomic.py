from __future__ import annotations

import asyncio
from hashlib import sha256
from types import SimpleNamespace

import pytest


@pytest.fixture
def media(monkeypatch, tmp_path):
    from app import media_store

    monkeypatch.setattr(media_store.config, "MEDIA_DIR", tmp_path)
    events = []
    monkeypatch.setattr(media_store.db, "mark_download_ok", lambda *args: events.append(("ok", args)))
    monkeypatch.setattr(media_store.db, "mark_download_failed", lambda *args: events.append(("failed", args)))
    row = {
        "id": 7, "media_kind": "sticker", "sticker_format": "static",
        "tg_document_id": "abcd", "file_ext": ".webp",
        "access_hash": "42", "file_reference": b"reference",
    }
    target = tmp_path / "stickers" / "static" / "abcd.webp"
    return media_store, row, target, events


@pytest.mark.asyncio
async def test_download_publishes_complete_file_atomically(media):
    media_store, row, target, events = media

    class Client:
        async def download_document(self, **kw):
            assert kw["dest_path"].suffix == ".part"
            kw["dest_path"].write_bytes(b"new media")

    await media_store.download_one(Client(), row, asyncio.Semaphore(1))
    assert target.read_bytes() == b"new media"
    assert not target.with_name(target.name + ".part").exists()
    assert events == [("ok", (7, str(target), sha256(b"new media").hexdigest(), 9))]


@pytest.mark.asyncio
async def test_failed_download_preserves_previous_file_and_cleans_part(media):
    from app.errors import DownloadError

    media_store, row, target, events = media
    target.parent.mkdir(parents=True)
    target.write_bytes(b"original complete media")

    class Client:
        async def download_document(self, **kw):
            kw["dest_path"].write_bytes(b"incomplete")
            raise DownloadError("request interrupted")

    await media_store.download_one(Client(), row, asyncio.Semaphore(1))
    assert target.read_bytes() == b"original complete media"
    assert not target.with_name(target.name + ".part").exists()
    assert events[0][0] == "failed"


@pytest.mark.asyncio
async def test_download_aborts_before_network_when_disk_low(media, monkeypatch):
    media_store, row, target, events = media
    monkeypatch.setattr(
        media_store.shutil, "disk_usage",
        lambda _path: SimpleNamespace(free=1000),
    )

    class Client:
        async def download_document(self, **_kw):
            pytest.fail("must not request media when disk is low")

    await media_store.download_one(Client(), row, asyncio.Semaphore(1))
    assert events[0][0] == "failed"
    assert not target.exists()
