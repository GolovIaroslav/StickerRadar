"""A transient Telegram command-menu error must not block bot startup."""
from __future__ import annotations

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import SetMyCommands


@pytest.fixture
def startup_fakes(monkeypatch):
    import aiogram

    from app import bot as bot_module
    from app import main, tg_user

    events: list[str] = []

    class FakeBot:
        def __init__(self, *, token):
            assert token

        async def __aenter__(self):
            events.append("bot_open")
            return self

        async def __aexit__(self, *_args):
            events.append("bot_close")

    class FakeDispatcher:
        async def start_polling(self, bot, *, handle_signals, tg_client, **kwargs):
            assert isinstance(bot, FakeBot)
            assert handle_signals is False
            assert isinstance(tg_client, FakeUserClient)
            events.append("polling")

    class FakeUserClient:
        def __init__(self, *_args):
            pass

        async def __aenter__(self):
            events.append("telegram_open")
            return self

        async def __aexit__(self, *_args):
            events.append("telegram_close")

        async def keepalive(self):
            events.append("keepalive")

    async def no_idle_wait():
        events.append("idle_task")

    monkeypatch.setattr(aiogram, "Bot", FakeBot)
    monkeypatch.setattr(tg_user, "TgUserClient", FakeUserClient)
    monkeypatch.setattr(bot_module, "build_dispatcher", FakeDispatcher)
    monkeypatch.setattr(main, "_idle_unload_task", no_idle_wait)
    monkeypatch.setattr(main.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(main.config, "BOT_TOKEN", "123456:TEST")
    return events, main, bot_module


@pytest.mark.asyncio
async def test_transient_dns_failure_does_not_prevent_polling(startup_fakes, monkeypatch):
    events, main, bot_module = startup_fakes

    async def unavailable_menu(_bot):
        events.append("menu_failed")
        raise TelegramNetworkError(
            SetMyCommands(commands=[]), "Temporary failure in name resolution"
        )

    monkeypatch.setattr(bot_module, "register_commands", unavailable_menu)
    await main._run()
    assert "polling" in events
    assert "telegram_close" in events
    assert events[-1] == "bot_close"


@pytest.mark.asyncio
async def test_invalid_command_error_still_propagates(startup_fakes, monkeypatch):
    events, main, bot_module = startup_fakes

    async def invalid_menu(_bot):
        raise TelegramBadRequest(SetMyCommands(commands=[]), "invalid commands")

    monkeypatch.setattr(bot_module, "register_commands", invalid_menu)
    with pytest.raises(TelegramBadRequest):
        await main._run()
    assert "polling" not in events
    assert events[-1] == "bot_close"


@pytest.mark.asyncio
async def test_bot_session_closes_if_telegram_user_client_fails(startup_fakes, monkeypatch):
    events, main, bot_module = startup_fakes

    async def menu_ok(_bot):
        events.append("menu_ok")

    class BrokenUserClient:
        def __init__(self, *_args):
            pass

        async def __aenter__(self):
            raise OSError("Telegram user session unavailable")

        async def __aexit__(self, *_args):
            events.append("telegram_close")

    from app import tg_user

    monkeypatch.setattr(bot_module, "register_commands", menu_ok)
    monkeypatch.setattr(tg_user, "TgUserClient", BrokenUserClient)
    with pytest.raises(OSError, match="unavailable"):
        await main._run()
    assert events[-1] == "bot_close"
