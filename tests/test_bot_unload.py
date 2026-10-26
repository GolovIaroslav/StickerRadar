from __future__ import annotations

import threading
from types import SimpleNamespace


class _Message:
    def __init__(self, user_id: int, text: str | None = None) -> None:
        self.from_user = SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=123)
        self.text = text
        self.answers: list[str] = []

    async def answer(self, text: str) -> None:
        self.answers.append(text)


async def test_unload_command_is_owner_only(monkeypatch):
    from app import bot, config, embeddings, text_embed

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(
        embeddings,
        "unload_shared_embedder",
        lambda: (_ for _ in ()).throw(AssertionError("must not unload for non-owner")),
    )
    monkeypatch.setattr(
        text_embed,
        "unload_shared_text_embedder",
        lambda: (_ for _ in ()).throw(AssertionError("must not unload for non-owner")),
    )
    message = _Message(user_id=11)

    await bot.cmd_unload(message)

    assert message.answers == []


async def test_unload_command_releases_both_models_off_event_loop(monkeypatch):
    from app import bot, config, embeddings, text_embed

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    main_thread = threading.get_ident()
    worker_threads: list[int] = []

    def unload() -> bool:
        worker_threads.append(threading.get_ident())
        return True

    monkeypatch.setattr(embeddings, "unload_shared_embedder", unload)
    monkeypatch.setattr(text_embed, "unload_shared_text_embedder", unload)
    monkeypatch.setattr(bot, "_cuda_context_active", lambda: False)
    message = _Message(user_id=10)

    await bot.cmd_unload(message)

    assert len(worker_threads) == 2
    assert all(thread_id != main_thread for thread_id in worker_threads)
    assert message.answers == [
        "🧹 Unloaded from RAM/VRAM: image embedding model, text embedding server."
    ]


async def test_unload_restarts_systemd_bot_to_release_retained_cuda_context(monkeypatch):
    from app import bot, config, embeddings, text_embed

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(embeddings, "unload_shared_embedder", lambda: False)
    monkeypatch.setattr(text_embed, "unload_shared_text_embedder", lambda: False)
    monkeypatch.setattr(bot, "_cuda_context_active", lambda: True)
    monkeypatch.setattr(bot, "_is_systemd_managed", lambda: True)
    restarts: list[bool] = []
    monkeypatch.setattr(bot, "_schedule_process_restart", lambda: restarts.append(True))
    message = _Message(user_id=10)

    await bot.cmd_unload(message)

    assert message.answers == [
        "No StickerRadar model was loaded. Restarting the bot to release the remaining CUDA context."
    ]
    assert restarts == [True]


async def test_query_reports_no_results_instead_of_a_send_failure(monkeypatch):
    from app import bot, config, db

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(db, "get_status_counts", lambda: {"total": 1, "embedded": 1})
    monkeypatch.setattr(db, "count_embeddings_for_model", lambda _model: 1)

    async def no_candidates(*_args, **_kwargs):
        return 0, 0, False

    monkeypatch.setattr(bot, "_send_query_page", no_candidates)
    message = _Message(user_id=10, text="несуществующий запрос")

    await bot.handle_query(message, SimpleNamespace())

    assert message.answers == ["Не нашёл результатов в индексированной коллекции."]


async def test_text_query_uses_fallback_when_active_visual_index_is_empty(monkeypatch):
    from app import bot, config, db

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(db, "get_status_counts", lambda: {"total": 2, "embedded": 0})
    monkeypatch.setattr(db, "count_embeddings_for_model", lambda _model: 0)
    queries = []

    async def fallback_page(_bot, _chat, query):
        queries.append(query)
        return 1, 1, False

    monkeypatch.setattr(bot, "_send_query_page", fallback_page)
    message = _Message(user_id=10, text="кот")
    await bot.handle_query(message, SimpleNamespace())

    assert queries == ["кот"]
    assert message.answers == []


async def test_text_query_with_no_media_still_requires_sync(monkeypatch):
    from app import bot, config, db

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(db, "get_status_counts", lambda: {"total": 0, "embedded": 0})

    async def forbidden_search(*_args, **_kwargs):
        raise AssertionError("Empty collection should not launch models")

    monkeypatch.setattr(bot, "_send_query_page", forbidden_search)
    message = _Message(user_id=10, text="кот")
    await bot.handle_query(message, SimpleNamespace())
    assert len(message.answers) == 1
    assert "Run /sync first" in message.answers[0]
