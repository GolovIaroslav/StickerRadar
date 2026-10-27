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



@pytest.mark.asyncio
async def test_delivery_diagnostics_disambiguate_history_only_skip(monkeypatch, tmp_path):
    from app import sender

    item = _media(tmp_path / "missing.webp")
    monkeypatch.setattr(sender.db, "recent_sent_media", lambda *_args: {item.media_id})
    monkeypatch.setattr(sender.db, "recent_sent_packs", lambda *_args: set())
    report = sender.DeliveryDiagnostics()

    class NoCallsBot:
        async def send_sticker(self, *args, **kwargs):
            raise AssertionError("Telegram should not be contacted on history skip")

    sent = await sender.send_results(
        NoCallsBot(), 77, [item], delay_ms=0, diagnostics=report,
    )
    assert sent == 0
    assert report.attempted == 0
    assert report.skipped_history == 1
    assert report.failures == {}


@pytest.mark.asyncio
async def test_delivery_diagnostics_classify_missing_file_without_api(tmp_path):
    from app import sender

    item = _media(tmp_path / "gone.webp", cached=False)
    report = sender.DeliveryDiagnostics()

    class NoCallsBot:
        async def send_sticker(self, *args, **kwargs):
            raise AssertionError("No local media, no API call")

    sent = await sender.send_results(
        NoCallsBot(), 77, [item], delay_ms=0,
        exclude_recent=False, diagnostics=report,
    )
    assert sent == 0
    assert report.attempted == 1
    assert report.failures == {"missing_file": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("network", [False, True])
async def test_delivery_diagnostics_classify_api_vs_network(monkeypatch, tmp_path, network):
    from app import sender

    src = tmp_path / "media.webp"
    src.write_bytes(b"sticker")
    item = _media(src)
    calls = []

    class FailingBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            calls.append(sticker)
            method = SendSticker(chat_id=chat_id, sticker=sticker)
            if network:
                raise TelegramNetworkError(method, "timeout")
            raise TelegramBadRequest(method, "chat not found")

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(sender.asyncio, "sleep", no_sleep)
    report = sender.DeliveryDiagnostics()
    sent = await sender.send_results(
        FailingBot(), 77, [item], delay_ms=0,
        exclude_recent=False, diagnostics=report,
    )
    assert sent == 0
    assert report.attempted == 1
    assert report.failures == {("network_error" if network else "telegram_rejection"): 1}
    assert calls == ["old-id"] * (2 if network else 1)



@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sticker", "gif"])
async def test_successful_api_upload_remains_successful_if_file_id_cache_fails(
    monkeypatch, tmp_path, kind,
):
    import sqlite3

    from app import sender

    source = tmp_path / ("source.webp" if kind == "sticker" else "source.mp4")
    source.write_bytes(b"synthetic")
    calls = []

    class FakeBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            calls.append("sticker")
            return SimpleNamespace(
                sticker=SimpleNamespace(file_id="ok", file_unique_id="unique"),
            )

        async def send_animation(self, chat_id, animation, **kwargs):
            calls.append("animation")
            return SimpleNamespace(
                animation=SimpleNamespace(file_id="ok", file_unique_id="unique"),
            )

    def fail_cache(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sender.db, "save_bot_file_id", fail_cache)
    failure_reasons = []
    ok = await sender.send_result(
        FakeBot(), 77, _media(source, kind=kind, cached=False),
        failure_reasons=failure_reasons,
    )
    assert ok is True
    assert failure_reasons == []
    assert calls == ["sticker" if kind == "sticker" else "animation"]


@pytest.mark.asyncio
async def test_successful_delivery_counts_once_if_history_write_fails(
    monkeypatch, tmp_path,
):
    import sqlite3

    from app import sender

    first = _media(tmp_path / "not-needed-1.webp")
    second = _media(tmp_path / "not-needed-2.webp")
    second.media_id = 43
    first.set_short_name = "one-pack"
    second.set_short_name = "two-pack"
    seen = []

    class FakeBot:
        async def send_sticker(self, chat_id, sticker, **kwargs):
            seen.append(sticker)
            return SimpleNamespace()

    def fail_history(*_args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sender.db, "record_sent_media", fail_history)
    diagnostics = sender.DeliveryDiagnostics()
    count = await sender.send_results(
        FakeBot(), 77, [first, second], delay_ms=0,
        exclude_recent=False, diagnostics=diagnostics,
    )
    assert count == 1
    assert seen == ["old-id"]
    assert diagnostics.attempted == 1
    assert diagnostics.persistence_failures == 1
    assert diagnostics.failures == {}


@pytest.mark.asyncio
async def test_sender_can_deliver_three_from_one_pack_for_text_search(monkeypatch):
    from app import sender

    items = [
        SimpleNamespace(media_id=mid, set_short_name="GXPNEPMHST")
        for mid in [1348, 1360, 1340, 1341]
    ]
    delivered = []
    history = []

    async def fake_send(_bot, _chat_id, result):
        delivered.append(result.media_id)
        return True

    monkeypatch.setattr(sender, "send_result", fake_send)
    monkeypatch.setattr(sender.db, "record_sent_media", lambda _chat, mid: history.append(mid))
    sent = await sender.send_results(
        object(), 100, items, delay_ms=0,
        exclude_recent=False, max_per_pack=3,
    )
    assert sent == 3
    assert delivered == [1348, 1360, 1340]
    assert history == delivered


@pytest.mark.asyncio
async def test_sender_reply_default_still_limits_one_per_pack(monkeypatch):
    from app import sender

    items = [
        SimpleNamespace(media_id=mid, set_short_name="same")
        for mid in [111, 112, 113]
    ]
    delivered = []

    async def fake_send(_bot, _chat_id, result):
        delivered.append(result.media_id)
        return True

    monkeypatch.setattr(sender, "send_result", fake_send)
    monkeypatch.setattr(sender.db, "record_sent_media", lambda *_: None)
    sent = await sender.send_results(
        object(), 100, items, delay_ms=0, exclude_recent=False,
    )
    assert sent == 1
    assert delivered == [111]
