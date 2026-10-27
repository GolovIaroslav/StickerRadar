from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest


def test_parse_scoped_queries_preserves_default_search():
    from app.bot import _parse_scoped_query

    assert _parse_scoped_query("sleeping cat") == ("sleeping cat", None)
    assert _parse_scoped_query("GIF: sleeping cat") == ("sleeping cat", "gif")
    assert _parse_scoped_query("sticker: laughing cat") == ("laughing cat", "sticker")
    assert _parse_scoped_query("gif:") == ("", "gif")


@pytest.mark.asyncio
async def test_gif_search_stays_scoped_through_more_pages(monkeypatch):
    from app import bot, config, search, sender

    monkeypatch.setattr(config, "TOP_K", 2)
    calls = []
    all_results = [
        SimpleNamespace(media_id=i, set_short_name=None, media_kind="gif")
        for i in (11, 12, 13)
    ]

    def fake_search(query, top_k, *, media_kind=None, active_only=False):
        calls.append((query, top_k, media_kind, active_only))
        return all_results[:top_k]

    async def fake_send(_bot, _chat, batch, *, exclude_recent, max_per_pack=1):
        assert exclude_recent is False
        assert all(result.media_kind == "gif" for result in batch)
        return len(batch)

    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(sender, "send_results", fake_send)

    first = await bot._send_query_page(object(), 123, "gif: sleeping cat")
    assert first == (2, 2, True)
    second = await bot._send_query_page(
        object(), 123, "gif: sleeping cat", cursor=first[1]
    )
    assert second == (1, 3, False)
    assert calls == [
        ("sleeping cat", 3, "gif", True), ("sleeping cat", 5, "gif", True)
    ]


@pytest.mark.asyncio
async def test_unscoped_bot_search_excludes_removed_media(monkeypatch):
    from app import bot, config, search, sender

    monkeypatch.setattr(config, "TOP_K", 2)
    seen = []
    active_results = [
        SimpleNamespace(media_id=1, set_short_name=None, media_kind="sticker"),
        SimpleNamespace(media_id=2, set_short_name=None, media_kind="gif"),
    ]

    def fake_search(query, top_k, *, media_kind=None, active_only=False):
        seen.append((query, media_kind, active_only))
        return active_results[:top_k] if active_only else [
            SimpleNamespace(media_id=3, set_short_name=None, media_kind="gif")
        ]

    async def fake_send(_bot, _chat, batch, *, exclude_recent, max_per_pack=1):
        assert [item.media_id for item in batch] == [1, 2]
        return len(batch)

    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(sender, "send_results", fake_send)

    assert await bot._send_query_page(object(), 123, "sleepy cat") == (2, 2, False)
    assert seen == [("sleepy cat", None, True)]


@pytest.mark.asyncio
async def test_exactly_one_full_page_does_not_offer_empty_more(monkeypatch):
    from app import bot, config, search, sender

    monkeypatch.setattr(config, "TOP_K", 2)
    results = [
        SimpleNamespace(media_id=i, set_short_name=None, media_kind="gif")
        for i in (101, 102)
    ]
    requested = []

    def fake_search(query, limit, *, media_kind=None, active_only=False):
        requested.append(limit)
        assert query == "cat" and media_kind == "gif" and active_only
        return results[:limit]

    async def fake_send(_bot, _chat, batch, *, exclude_recent, max_per_pack=1):
        return len(batch)

    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(sender, "send_results", fake_send)
    assert await bot._send_query_page(object(), 123, "gif: cat") == (2, 2, False)
    assert requested[0] > 2  # Verify that the last item really is the last.


@pytest.mark.asyncio
async def test_total_send_failure_does_not_scan_entire_index(monkeypatch):
    from app import bot, config, search, sender

    monkeypatch.setattr(config, "TOP_K", 2)
    calls = []
    many = [
        SimpleNamespace(media_id=i, set_short_name=None, media_kind="gif")
        for i in range(1000)
    ]

    def fake_search(query, limit, *, media_kind=None, active_only=False):
        calls.append(limit)
        if len(calls) > 3:
            raise AssertionError("Unbounded scan while Telegram sends fail")
        return many[:limit]

    async def fail_send(_bot, _chat, batch, *, exclude_recent, max_per_pack=1):
        return 0

    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(sender, "send_results", fail_send)
    sent, _cursor, _has_more = await bot._send_query_page(object(), 123, "gif: cat")
    assert sent == 0
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_partial_send_uses_remaining_candidate_without_fake_more(monkeypatch):
    from app import bot, config, search, sender

    monkeypatch.setattr(config, "TOP_K", 2)
    results = [
        SimpleNamespace(media_id=i, set_short_name=None, media_kind="gif")
        for i in (201, 202, 203)
    ]
    requested = []
    batches = []

    def fake_search(query, limit, *, media_kind=None, active_only=False):
        requested.append(limit)
        return results[:limit]

    async def fake_send(_bot, _chat, batch, *, exclude_recent, max_per_pack=1):
        batches.append([result.media_id for result in batch])
        return 1

    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(sender, "send_results", fake_send)
    assert await bot._send_query_page(object(), 123, "gif: cat") == (2, 3, False)
    assert batches == [[201, 202], [203]]
    assert requested[-1] > 3


@pytest.mark.asyncio
async def test_gif_command_requires_query_and_reuses_search(monkeypatch):
    from app import bot, config

    calls = []
    replies = []

    async def fake_run(_message, _bot, query):
        calls.append(query)

    async def fake_answer(text):
        replies.append(text)

    monkeypatch.setattr(bot, "_run_query", fake_run)
    user = SimpleNamespace(id=config.OWNER_USER_ID)
    message = SimpleNamespace(
        from_user=user, text="/gif funny dancing cat", answer=fake_answer
    )
    await bot.cmd_search_kind(message, object())
    assert calls == ["gif: funny dancing cat"]
    assert not replies

    message.text = "/gif"
    await bot.cmd_search_kind(message, object())
    assert replies and "/gif" in replies[0]


@pytest.mark.asyncio
async def test_more_button_keeps_original_gif_filter():
    from app import bot

    class FakeBot:
        async def send_message(self, *_args, **_kwargs):
            return SimpleNamespace(message_id=99000)

    bot._more_state.clear()
    try:
        await bot._send_more_button(FakeBot(), 123, "gif: white cat", 10, 10)
        assert bot._more_state[99000] == ("gif: white cat", 10, 10)
    finally:
        bot._more_state.clear()


@pytest.mark.asyncio
async def test_aiogram_dispatch_routes_gif_sticker_and_plain_text(monkeypatch):
    from aiogram import Bot
    from aiogram.types import Chat, Message, Update, User

    from app import bot, config

    # This unit test must not require the owner's private .env file.
    monkeypatch.setattr(config, "OWNER_USER_ID", 987654321)
    routed = []

    async def fake_run(_message, _bot, query):
        routed.append(query)

    monkeypatch.setattr(bot, "_run_query", fake_run)
    dispatcher = bot.build_dispatcher()
    telegram_bot = Bot(token="123456:TEST")
    try:
        for index, query in enumerate(
            ("/gif sleepy cat", "/sticker laughing cat", "gif: white cat"),
            start=1,
        ):
            message = Message(
                message_id=index,
                date=datetime.now(timezone.utc),
                chat=Chat(id=config.OWNER_USER_ID, type="private"),
                from_user=User(
                    id=config.OWNER_USER_ID, is_bot=False, first_name="Owner"
                ),
                text=query,
            )
            await dispatcher.feed_update(
                telegram_bot, Update(update_id=index, message=message)
            )
        assert routed == [
            "gif: sleepy cat", "sticker: laughing cat", "gif: white cat"
        ]

        stranger = Message(
            message_id=99, date=datetime.now(timezone.utc),
            chat=Chat(id=1234, type="private"),
            from_user=User(id=1234, is_bot=False, first_name="Other"),
            text="/gif dancing cat",
        )
        await dispatcher.feed_update(
            telegram_bot, Update(update_id=99, message=stranger)
        )
        assert len(routed) == 3
    finally:
        await telegram_bot.session.close()


@pytest.mark.asyncio
async def test_text_search_does_not_discard_top_three_from_one_pack(monkeypatch):
    from app import bot, config, search, sender

    monkeypatch.setattr(config, "TOP_K", 3)
    pack = "GXPNEPMHST_by_stikeri_stikeri_bot"
    results = [
        SimpleNamespace(media_id=1348, set_short_name=pack, media_kind="sticker"),
        SimpleNamespace(media_id=1360, set_short_name=pack, media_kind="sticker"),
        SimpleNamespace(media_id=1340, set_short_name=pack, media_kind="sticker"),
        SimpleNamespace(media_id=871, set_short_name="other", media_kind="sticker"),
    ]
    batches = []

    def fake_search(query, limit, *, media_kind=None, active_only=False):
        assert query == "африканец качок" and active_only
        return results[:limit]

    async def fake_send(_bot, _chat, batch, *, exclude_recent, max_per_pack=1):
        assert exclude_recent is False
        assert max_per_pack == 3
        batches.append([r.media_id for r in batch])
        return len(batch)

    monkeypatch.setattr(search, "search", fake_search)
    monkeypatch.setattr(sender, "send_results", fake_send)
    sent, cursor, more = await bot._send_query_page(
        object(), 42, "африканец качок",
    )
    assert sent == 3 and cursor == 3 and more is True
    assert batches == [[1348, 1360, 1340]]
