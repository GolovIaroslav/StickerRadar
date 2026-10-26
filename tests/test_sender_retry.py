from __future__ import annotations

from types import SimpleNamespace

import pytest
from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.methods import SendAnimation, SendSticker
from aiogram.types import FSInputFile


def _media(path, *, kind="sticker", cached=True):
    return SimpleNamespace(
        media_id=42, media_kind=kind, set_short_name=None, set_title=None,
        bot_file_id="old-id" if cached else None,
        bot_cache_status="cached" if cached else "missing",
        bot_send_method="sticker" if kind == "sticker" else "animation",
        local_path=str(path),
    )


@pytest.mark.asyncio
async def test_cached_send_retries_telegram_server_error(monkeypatch, tmp_path):
    from app import sender

    source = tmp_path / "original.webp"
    source.write_bytes(b"sticker")
    sent = []
    slept = []

    class FakeBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            sent.append(sticker)
            if len(sent) == 1:
                raise TelegramServerError(
                    SendSticker(chat_id=chat_id, sticker=sticker), "Bad Gateway"
                )
            return SimpleNamespace()

    async def no_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(sender.asyncio, "sleep", no_sleep)
    assert await sender.send_result(FakeBot(), 1, _media(source))
    assert sent == ["old-id", "old-id"]
    assert slept and 0 < slept[0] <= 2


@pytest.mark.asyncio
async def test_failed_cached_network_send_never_falls_through_to_upload(
    monkeypatch, tmp_path,
):
    from app import sender

    source = tmp_path / "original.webp"
    source.write_bytes(b"sticker")
    attempts = []

    class FakeBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            attempts.append(sticker)
            raise TelegramNetworkError(
                SendSticker(chat_id=chat_id, sticker=sticker),
                "Request timeout error",
            )

    async def no_sleep(_delay):
        return None

    monkeypatch.setattr(sender.asyncio, "sleep", no_sleep)
    assert not await sender.send_result(FakeBot(), 1, _media(source))
    assert attempts == ["old-id", "old-id"]


@pytest.mark.asyncio
async def test_invalid_cached_file_id_recovers_by_upload(monkeypatch, tmp_path):
    from app import sender

    source = tmp_path / "original.webp"
    source.write_bytes(b"sticker")
    attempts = []
    saved = []

    class FakeBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            attempts.append(sticker)
            if isinstance(sticker, str):
                raise TelegramBadRequest(
                    SendSticker(chat_id=chat_id, sticker=sticker),
                    "wrong file identifier",
                )
            return SimpleNamespace(
                sticker=SimpleNamespace(file_id="fresh", file_unique_id="new-unique")
            )

    monkeypatch.setattr(sender.db, "save_bot_file_id", lambda *a: saved.append(a))
    assert await sender.send_result(FakeBot(), 1, _media(source))
    assert attempts[0] == "old-id"
    assert isinstance(attempts[1], FSInputFile)
    assert saved == [(42, "fresh", "new-unique", "sticker")]


@pytest.mark.asyncio
async def test_unrelated_bad_request_does_not_reupload_file(tmp_path):
    from app import sender

    source = tmp_path / "original.webp"
    source.write_bytes(b"sticker")
    attempts = []

    class FakeBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            attempts.append(sticker)
            raise TelegramBadRequest(
                SendSticker(chat_id=chat_id, sticker=sticker), "chat not found"
            )

    assert not await sender.send_result(FakeBot(), 1, _media(source))
    assert attempts == ["old-id"]


@pytest.mark.asyncio
async def test_upload_honors_short_retry_after(monkeypatch, tmp_path):
    from app import sender

    source = tmp_path / "original.mp4"
    source.write_bytes(b"gif")
    attempts = []
    slept = []
    saved = []

    class FakeBot:
        async def send_animation(self, chat_id, animation, **kwargs):
            attempts.append(animation)
            if len(attempts) == 1:
                raise TelegramRetryAfter(
                    SendAnimation(chat_id=chat_id, animation=animation),
                    "Flood control exceeded", retry_after=2,
                )
            return SimpleNamespace(
                animation=SimpleNamespace(file_id="animation-new", file_unique_id="gif-u")
            )

    async def no_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(sender.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(sender.db, "save_bot_file_id", lambda *a: saved.append(a))
    assert await sender.send_result(FakeBot(), 1, _media(source, kind="gif", cached=False))
    assert len(attempts) == 2
    assert all(isinstance(x, FSInputFile) for x in attempts)
    assert slept == [2]
    assert saved == [(42, "animation-new", "gif-u", "animation")]
