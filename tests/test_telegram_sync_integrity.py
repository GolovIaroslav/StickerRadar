from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.mark.parametrize(
    ("method", "result_type"),
    [
        ("get_installed_sticker_sets", "MessagesAllStickersNotModified"),
        ("get_favorite_stickers", "MessagesFavedStickersNotModified"),
        ("get_recent_stickers", "MessagesRecentStickersNotModified"),
        ("get_saved_gifs", "MessagesSavedGifsNotModified"),
    ],
)
@pytest.mark.asyncio
async def test_not_modified_never_means_empty_source(method, result_type):
    from app import tg_user

    client = object.__new__(tg_user.TgUserClient)
    client._client = AsyncMock(return_value=getattr(tg_user, result_type)())

    with pytest.raises(RuntimeError, match="NotModified"):
        await getattr(client, method)()


@pytest.mark.asyncio
async def test_failed_pack_fetch_never_clears_installed_flags(monkeypatch):
    from app import scanner

    pack = SimpleNamespace(id=1, count=12, title="Broken", short_name="broken")

    class Client:
        async def get_installed_sticker_sets(self):
            return [pack]

        async def get_sticker_set_documents(self, _pack):
            return []

    cleared = []
    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scanner.db, "get_conn", lambda: None)
    monkeypatch.setattr(
        scanner.db, "clear_stale_source_flags",
        lambda *args, **kwargs: cleared.append((args, kwargs)),
    )

    with pytest.raises(RuntimeError, match="no documents"):
        await scanner._run_metadata_sync(None, client=Client())
    assert cleared == []


@pytest.mark.asyncio
async def test_partially_fetched_pack_never_clears_installed_flags(monkeypatch):
    from app import scanner

    pack = SimpleNamespace(id=1, count=12, title="Truncated", short_name="partial")

    class Client:
        async def get_installed_sticker_sets(self):
            return [pack]

        async def get_sticker_set_documents(self, _pack):
            return [SimpleNamespace(tg_document_id=str(n)) for n in range(11)]

        async def get_favorite_stickers(self):
            return []

        async def get_recent_stickers(self):
            return []

        async def get_saved_gifs(self):
            return []

    flags_cleared = []
    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scanner.db, "get_conn", lambda: None)
    monkeypatch.setattr(
        scanner.db, "get_status_counts",
        lambda: {"total": 0, "downloaded": 0, "previewed": 0, "embedded": 0, "failed": 0},
    )
    monkeypatch.setattr(scanner, "_upsert_sticker", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        scanner.db, "clear_stale_source_flags",
        lambda *args, **kwargs: flags_cleared.append((args, kwargs)),
    )

    with pytest.raises(RuntimeError, match="incomplete"):
        await scanner._run_metadata_sync(None, client=Client())
    assert flags_cleared == []
