from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


def _message(*, animated: bool = False, video: bool = False, filename: str | None = None):
    sticker = SimpleNamespace(is_animated=animated, is_video=video) if filename is None else None
    animation = SimpleNamespace(file_name=filename) if filename is not None else None
    return SimpleNamespace(sticker=sticker, animation=animation)


def test_inbound_suffix_for_telegram_sticker_types():
    from app.bot import _inbound_suffix

    assert _inbound_suffix(_message().sticker) == ".webp"
    assert _inbound_suffix(_message(animated=True).sticker) == ".tgs"
    assert _inbound_suffix(_message(video=True).sticker) == ".webm"


def test_inbound_suffix_preserves_gif_and_video_animation_extensions():
    from app.bot import _inbound_suffix

    assert _inbound_suffix(_message(filename="meme.gif").animation) == ".gif"
    assert _inbound_suffix(_message(filename="clip.mp4").animation) == ".mp4"


def test_select_visual_target_prefers_direct_media_then_reply_target():
    from app.bot import _select_visual_target

    direct = _message().sticker
    replied_gif = SimpleNamespace(mime_type="image/gif", file_name="reply.gif")
    message = SimpleNamespace(sticker=direct, animation=None, document=None,
                              reply_to_message=SimpleNamespace(sticker=None, animation=None, document=replied_gif))
    assert _select_visual_target(message) is direct

    text_reply = SimpleNamespace(sticker=None, animation=None, document=None,
                                 reply_to_message=SimpleNamespace(sticker=None, animation=None, document=replied_gif))
    assert _select_visual_target(text_reply) is replied_gif


def test_select_visual_target_rejects_non_gif_document():
    from app.bot import _select_visual_target

    pdf = SimpleNamespace(mime_type="application/pdf", file_name="not-a-gif.pdf")
    message = SimpleNamespace(sticker=None, animation=None, document=pdf, reply_to_message=None)
    assert _select_visual_target(message) is None



def test_reply_reuses_ranked_results_when_all_packs_recent(monkeypatch):
    from app import bot
    from app.search import SearchResult

    def result(mid):
        return SearchResult(mid, str(mid), "sticker", "static", None,
                            "cached", "sticker", "cached", f"pack-{mid}",
                            None, None, False, False, 1.0)
    candidates = [result(i) for i in range(1, 4)]
    monkeypatch.setattr(bot.db, "recent_sent_media", lambda *_args: {1, 2, 3})
    monkeypatch.setattr(bot.db, "recent_sent_packs", lambda *_args: {"pack-1", "pack-2", "pack-3"})
    monkeypatch.setattr(bot.db, "recent_sent_media_minutes", lambda *_args: set())
    selected = bot._reply_send_candidates(candidates, 9)
    assert selected and len(selected) <= 3
    assert len({x.set_short_name for x in selected}) == len(selected)



def test_reply_delivery_failure_message_matches_local_or_remote_reason():
    from app.bot import _reply_delivery_error
    from app.sender import DeliveryDiagnostics

    assert "истори" in _reply_delivery_error(
        DeliveryDiagnostics(skipped_history=10)
    ).lower()
    assert "файл" in _reply_delivery_error(
        DeliveryDiagnostics(attempted=1, failures={"missing_file": 1})
    ).lower()
    assert "сети" in _reply_delivery_error(
        DeliveryDiagnostics(attempted=1, failures={"network_error": 1})
    ).lower()
    assert "telegram" in _reply_delivery_error(
        DeliveryDiagnostics(attempted=1, failures={"telegram_rejection": 1})
    ).lower()



@pytest.mark.asyncio
@pytest.mark.parametrize(("reject_api", "cooldown", "history_failure"), [
    (False, False, False), (True, False, False), (False, True, False),
    (False, False, True),
])
async def test_reply_handler_fake_bot_reports_actual_delivery(
    monkeypatch, reject_api, cooldown, history_failure,
):
    from aiogram.exceptions import TelegramBadRequest
    from aiogram.methods import SendSticker

    from app import bot as bot_module
    from app import inbound_media
    from app.search import SearchResult

    item = SearchResult(
        media_id=7, tg_document_id="7", media_kind="sticker",
        sticker_format="static", local_path=None, bot_file_id="cached-sticker",
        bot_send_method="sticker", bot_cache_status="cached",
        set_short_name="pack7", set_title="pack7", emoji=None,
        is_favorite=False, is_recent=False, score=1.0,
    )
    monkeypatch.setattr(bot_module.config, "OWNER_USER_ID", 77)
    monkeypatch.setattr(bot_module.db, "count_embeddings_for_model", lambda *_: 1)
    monkeypatch.setattr(bot_module.db, "recent_sent_media", lambda *_: {7})
    monkeypatch.setattr(bot_module.db, "recent_sent_packs", lambda *_: {"pack7"})
    monkeypatch.setattr(
        bot_module.db, "recent_sent_media_minutes",
        lambda *_: {7} if cooldown else set(),
    )
    recorded = []

    def record_sent(*args):
        if history_failure:
            import sqlite3
            raise sqlite3.OperationalError("database is locked")
        recorded.append(args)

    monkeypatch.setattr(bot_module.db, "record_sent_media", record_sent)
    monkeypatch.setattr(
        inbound_media, "analyze_incoming_media", lambda *_args: ([item], "мне плохо"),
    )

    class FakeStatus:
        last = ""

        async def edit_text(self, text, **_kwargs):
            self.last = text

    status = FakeStatus()

    class FakeMessage:
        from_user = SimpleNamespace(id=77)
        chat = SimpleNamespace(id=77)
        sticker = SimpleNamespace(is_animated=False, is_video=False)
        animation = None
        document = None
        reply_to_message = None

        async def answer(self, *_args, **_kwargs):
            return status

    class FakeBot:
        calls = 0

        async def download(self, _media, destination):
            Path(destination).write_bytes(b"synthetic")

        async def send_sticker(self, chat_id, sticker, **_kwargs):
            self.calls += 1
            if reject_api:
                raise TelegramBadRequest(
                    SendSticker(chat_id=chat_id, sticker=sticker), "chat not found",
                )
            return SimpleNamespace()

    client = FakeBot()
    await bot_module.handle_reply_media(FakeMessage(), client)
    if cooldown:
        assert client.calls == 0
        assert not recorded
        assert "15 минут" in status.last
    elif reject_api:
        assert client.calls == 1
        assert not recorded
        assert "Telegram отклонил" in status.last
    elif history_failure:
        assert client.calls == 1
        assert not recorded
        assert "Готово: 1" in status.last
        assert "истори" in status.last.lower()
    else:
        assert client.calls == 1
        assert recorded == [(77, 7)]
        assert "Готово: 1" in status.last



@pytest.mark.parametrize(
    ("leading_score", "cooldown", "expected"),
    [(0.535, False, 1), (0.535, True, 2), (0.465, False, 2)],
)
def test_reply_history_allows_clear_outlier_without_immediate_repeats(
    monkeypatch, leading_score, cooldown, expected,
):
    from app import bot
    from app.search import SearchResult

    def media(mid, score):
        return SearchResult(
            mid, str(mid), "sticker", "static", None,
            f"cached-{mid}", "sticker", "cached",
            f"pack-{mid}", None, None, False, False, score,
        )

    monkeypatch.setattr(bot.db, "recent_sent_media", lambda *_: {1})
    monkeypatch.setattr(bot.db, "recent_sent_packs", lambda *_: {"pack-1"})
    monkeypatch.setattr(
        bot.db, "recent_sent_media_minutes",
        lambda *_args, **_kwargs: {1} if cooldown else set(),
        raising=False,
    )
    results = [media(1, leading_score), media(2, 0.453), media(3, 0.440)]
    selected = bot._reply_send_candidates(results, 77)
    assert selected
    assert selected[0].media_id == expected
    assert len(selected) <= len(results)



def test_reply_all_in_short_cooldown_must_not_repeat(monkeypatch):
    from app import bot
    from app.search import SearchResult

    def candidate(mid):
        return SearchResult(
            mid, str(mid), "sticker", "static", None,
            f"cached-{mid}", "sticker", "cached",
            f"pack-{mid}", None, None, False, False, 0.50,
        )

    monkeypatch.setattr(bot.db, "recent_sent_media", lambda *_: {1, 2})
    monkeypatch.setattr(bot.db, "recent_sent_packs", lambda *_: {"pack-1", "pack-2"})
    monkeypatch.setattr(bot.db, "recent_sent_media_minutes", lambda *_: {1, 2})
    assert bot._reply_send_candidates([candidate(1), candidate(2)], 77) == []



@pytest.mark.asyncio
async def test_reply_history_read_failure_reports_sqlite_not_media_decode(
    monkeypatch,
):
    import sqlite3

    from app import bot as module
    from app import inbound_media

    monkeypatch.setattr(module.config, "OWNER_USER_ID", 77)
    monkeypatch.setattr(module.db, "count_embeddings_for_model", lambda *_: 1)
    monkeypatch.setattr(
        inbound_media,
        "analyze_incoming_media",
        lambda *_: ([SimpleNamespace(media_id=2, set_short_name="pack", score=1.0)], "text"),
    )

    def broken_history(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(module.db, "recent_sent_media", broken_history)

    class Status:
        text = ""

        async def edit_text(self, text, **_kwargs):
            self.text = text

    status = Status()

    class Message:
        from_user = SimpleNamespace(id=77)
        chat = SimpleNamespace(id=77)
        sticker = SimpleNamespace(is_animated=False, is_video=False)
        animation = document = reply_to_message = None

        async def answer(self, *_args, **_kwargs):
            return status

    class FakeBot:
        calls = 0

        async def download(self, _media, destination):
            Path(destination).write_bytes(b"test")

        async def send_sticker(self, *_args, **_kwargs):
            self.calls += 1
            raise AssertionError("History is unavailable: sending would bypass cooldown")

    client = FakeBot()
    await module.handle_reply_media(Message(), client)
    assert client.calls == 0
    assert "истори" in status.text.lower()
    assert "медиа" not in status.text.lower()
