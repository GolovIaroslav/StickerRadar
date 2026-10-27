from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.search import SearchResult


def _result(mid: int) -> SearchResult:
    return SearchResult(
        media_id=mid, tg_document_id=str(mid),
        media_kind="sticker", sticker_format="static",
        local_path=None, bot_file_id=f"cached-{mid}",
        bot_send_method="sticker", bot_cache_status="cached",
        set_short_name=f"pack-{mid}", set_title=None, emoji=None,
        is_favorite=False, is_recent=False, score=1.0 - mid / 1000,
    )


def test_reply_history_has_multiple_alternatives_when_all_older(monkeypatch):
    from app import bot

    hits = [_result(mid) for mid in range(1, 26)]
    monkeypatch.setattr(bot.db, "recent_sent_media", lambda _chat: set(range(1, 26)))
    monkeypatch.setattr(
        bot.db, "recent_sent_packs", lambda _chat: {f"pack-{mid}" for mid in range(1, 26)},
    )
    monkeypatch.setattr(bot.db, "recent_sent_media_minutes", lambda _chat: {1, 2, 3})
    selected = bot._reply_send_candidates(hits, 77)
    assert [x.media_id for x in selected] == list(range(4, 26))


def test_reply_history_prefers_fresh_then_fills_from_older(monkeypatch):
    from app import bot

    hits = [_result(mid) for mid in range(1, 17)]
    monkeypatch.setattr(bot.db, "recent_sent_media", lambda _chat: set(range(2, 16)))
    monkeypatch.setattr(
        bot.db, "recent_sent_packs", lambda _chat: {f"pack-{mid}" for mid in range(2, 16)},
    )
    monkeypatch.setattr(bot.db, "recent_sent_media_minutes", lambda _chat: set())
    selected = bot._reply_send_candidates(hits, 77)
    assert [x.media_id for x in selected[:3]] == [1, 16, 2]
    assert len(selected) == 16


@pytest.mark.asyncio
async def test_reply_sends_ten_and_more_pages_without_repeats(monkeypatch):
    from app import bot, inbound_media

    bot._reply_more_state.clear()
    monkeypatch.setattr(bot.config, "OWNER_USER_ID", 77)
    monkeypatch.setattr(bot.db, "count_embeddings_for_model", lambda _: 1)
    monkeypatch.setattr(bot.db, "recent_sent_media", lambda _: set())
    monkeypatch.setattr(bot.db, "recent_sent_packs", lambda _: set())
    monkeypatch.setattr(bot.db, "recent_sent_media_minutes", lambda _: set())
    history: list[int] = []
    monkeypatch.setattr(bot.db, "record_sent_media", lambda _chat, mid: history.append(mid))
    requested: list[int] = []

    def analyze(_incoming, _temp, top_k):
        requested.append(top_k)
        return [_result(mid) for mid in range(1, 26)], "мне плохо"

    monkeypatch.setattr(inbound_media, "analyze_incoming_media", analyze)

    class Status:
        message_id = 900
        text = ""
        markup = None

        async def edit_text(self, text, **kwargs):
            self.text = text
            self.markup = kwargs.get("reply_markup")

    status = Status()

    class Incoming:
        from_user = SimpleNamespace(id=77)
        chat = SimpleNamespace(id=77)
        sticker = SimpleNamespace(is_animated=False, is_video=False)
        animation = document = reply_to_message = None

        async def answer(self, *_args, **_kwargs):
            return status

    class FakeBot:
        sends: list[int] = []
        button_messages: list[SimpleNamespace] = []

        async def download(self, _media, destination):
            Path(destination).write_bytes(b"fake media")

        async def send_sticker(self, _chat, sticker, **_kwargs):
            assert sticker.startswith("cached-")
            self.sends.append(int(sticker.removeprefix("cached-")))
            return SimpleNamespace()

        async def send_message(self, chat_id, text, **kwargs):
            message = SimpleNamespace(
                message_id=901 + len(self.button_messages),
                chat=SimpleNamespace(id=chat_id),
                text=text,
                reply_markup=kwargs.get("reply_markup"),
            )
            self.button_messages.append(message)
            return message

    client = FakeBot()

    class ButtonMessage:
        def __init__(self, mid):
            self.message_id = mid
            self.chat = SimpleNamespace(id=77)
            self.removed = False

        async def edit_reply_markup(self, **_kwargs):
            self.removed = True

    class Callback:
        def __init__(self, mid):
            self.message = ButtonMessage(mid)
            self.from_user = SimpleNamespace(id=77)
            self.responses: list[str | None] = []

        async def answer(self, text=None):
            self.responses.append(text)

    try:
        await bot.handle_reply_media(Incoming(), client)
        assert requested == [50]
        assert client.sends == list(range(1, 11))
        assert "Готово: 10" in status.text
        assert status.markup.inline_keyboard[0][0].callback_data == "reply_more"
        assert (77, 900) in bot._reply_more_state

        first = Callback(900)
        await bot.handle_reply_more(first, client)
        assert client.sends == list(range(1, 21))
        assert first.message.removed
        assert len(client.button_messages) == 1
        assert client.button_messages[0].reply_markup.inline_keyboard[0][0].callback_data == "reply_more"

        second = Callback(901)
        await bot.handle_reply_more(second, client)
        assert client.sends == list(range(1, 26))
        assert len(client.button_messages) == 1  # no empty More button

        await bot.handle_reply_more(first, client)
        assert client.sends == list(range(1, 26))  # old callbacks never replay
        assert len(history) == 25 and len(set(history)) == 25
        assert not bot._reply_more_state
    finally:
        bot._reply_more_state.clear()


@pytest.mark.asyncio
async def test_reply_more_does_not_cross_chats_or_accept_nonowner(monkeypatch):
    from app import bot

    bot._reply_more_state.clear()
    monkeypatch.setattr(bot.config, "OWNER_USER_ID", 77)
    items = [_result(mid) for mid in range(1, 21)]
    bot._reply_more_state[(77, 111)] = (items, 10, 10)

    class Callback:
        def __init__(self, chat_id, user_id):
            self.message = SimpleNamespace(
                message_id=111, chat=SimpleNamespace(id=chat_id)
            )
            self.from_user = SimpleNamespace(id=user_id)
            self.responses = []

        async def answer(self, text=None):
            self.responses.append(text)

    class FakeBot:
        async def send_sticker(self, *_a, **_kw):
            raise AssertionError("Unauthorized reply callback sent media")

    try:
        await bot.handle_reply_more(Callback(77, 999), FakeBot())
        assert (77, 111) in bot._reply_more_state
        await bot.handle_reply_more(Callback(88, 77), FakeBot())
        assert (77, 111) in bot._reply_more_state
    finally:
        bot._reply_more_state.clear()


@pytest.mark.asyncio
async def test_reply_exactly_ten_does_not_show_empty_more(monkeypatch):
    from app import bot, sender

    attempted = []
    async def fake_send(_bot, _chat, batch, *, exclude_recent, diagnostics):
        assert exclude_recent is False
        attempted.extend(x.media_id for x in batch)
        return len(batch)

    monkeypatch.setattr(sender, "send_results", fake_send)
    candidates = [_result(x) for x in range(1, 11)]
    sent, cursor, more, report = await bot._send_reply_page(object(), 77, candidates)
    assert (sent, cursor, more) == (10, 10, False)
    assert attempted == list(range(1, 11))
    assert report.persistence_failures == 0


@pytest.mark.asyncio
async def test_reply_paging_stops_when_telegram_rejects_batch(monkeypatch):
    from app import bot, sender

    calls = []
    async def broken_send(_bot, _chat, batch, *, exclude_recent, diagnostics):
        calls.append([x.media_id for x in batch])
        diagnostics.attempted += len(batch)
        diagnostics.record_failure("telegram_rejection")
        return 0

    monkeypatch.setattr(sender, "send_results", broken_send)
    candidates = [_result(x) for x in range(1, 51)]
    sent, cursor, more, report = await bot._send_reply_page(object(), 77, candidates)
    assert sent == 0 and cursor == 10
    assert len(calls) == 1  # Never blast through 50 messages after a Bot API failure
    assert report.failures == {"telegram_rejection": 1}
