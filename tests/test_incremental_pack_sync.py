"""Incremental installed-pack metadata sync regression tests."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import scanner


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remote_hash", "saved_hash", "cached_ids", "expected_fetch"),
    [
        (710, "710:2", {"101", "102"}, False),
        (711, "710:2", {"101", "102"}, True),
        (710, "710:2", {"101"}, True),
        (710, None, {"101", "102"}, True),
        (0, "0:2", {"101", "102"}, True),
    ],
)
async def test_metadata_sync_skips_only_verified_unchanged_packs(
    monkeypatch, remote_hash, saved_hash, cached_ids, expected_fetch
):
    pack = SimpleNamespace(
        id=42, hash=remote_hash, title="Tests", short_name="testpack",
        count=2,
    )
    docs = [SimpleNamespace(tg_document_id=id_) for id_ in ("101", "103")]
    calls = []
    saved = []
    clears = []
    class Client:
        async def get_installed_sticker_sets(self):
            return [pack]
        async def get_sticker_set_documents(self, _pack):
            calls.append("fetch")
            return docs
        async def get_favorite_stickers(self):
            return []
        async def get_recent_stickers(self):
            return []
        async def get_saved_gifs(self):
            return []

    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scanner.db, "get_conn", lambda: None)
    monkeypatch.setattr(scanner.db, "get_status_counts", lambda: {
        "total": 2, "downloaded": 2, "previewed": 2, "embedded": 2, "failed": 0
    })
    monkeypatch.setattr(scanner.db, "get_app_state", lambda key: saved_hash)
    monkeypatch.setattr(scanner.db, "list_installed_pack_ids", lambda key: cached_ids)
    monkeypatch.setattr(scanner.db, "set_app_state", lambda key, val: saved.append((key, val)))
    monkeypatch.setattr(scanner.db, "clear_stale_source_flags", lambda *a, **k: clears.append((a, k)))
    monkeypatch.setattr(scanner, "_upsert_sticker", lambda doc, **flags: calls.append(doc.tg_document_id))
    await scanner._run_metadata_sync(None, client=Client())
    assert ("fetch" in calls) is expected_fetch
    assert sum(x in ("101", "103") for x in calls) == (2 if expected_fetch else 0)
    if expected_fetch:
        assert saved == [("installed_pack_hash:42", f"{remote_hash}:2")] if remote_hash else saved == []
        assert clears[0][0][0] == {"101", "103"}
    else:
        assert saved == []
        assert clears[0][0][0] == {"101", "102"}


@pytest.mark.asyncio
async def test_failed_changed_pack_never_updates_cache_or_clears_flags(monkeypatch):
    pack = SimpleNamespace(
        id=42, hash=712, title="Tests", short_name="testpack", count=2
    )
    class Client:
        async def get_installed_sticker_sets(self):
            return [pack]
        async def get_sticker_set_documents(self, _pack):
            return [SimpleNamespace(tg_document_id="101")]
    changed = []
    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scanner.db, "get_conn", lambda: None)
    monkeypatch.setattr(scanner.db, "get_app_state", lambda key: "710:2")
    monkeypatch.setattr(scanner.db, "list_installed_pack_ids", lambda key: {"101", "102"})
    monkeypatch.setattr(scanner.db, "set_app_state", lambda *args: changed.append("cache"))
    monkeypatch.setattr(scanner.db, "clear_stale_source_flags", lambda *a, **k: changed.append("clear"))
    with pytest.raises(RuntimeError, match="incomplete"):
        await scanner._run_metadata_sync(None, client=Client())
    assert changed == []


def test_db_cached_pack_invalidated_by_missing_download(monkeypatch):
    import sqlite3

    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE media_items (tg_document_id TEXT, set_id TEXT, "
        "is_installed INTEGER, download_status TEXT)"
    )
    conn.executemany(
        "INSERT INTO media_items VALUES (?, '42', 1, ?)",
        [("101", "ok"), ("102", "pending")],
    )
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    assert db.list_installed_pack_ids("42") == set()
    conn.execute("UPDATE media_items SET download_status='ok'")
    assert db.list_installed_pack_ids("42") == {"101", "102"}
    conn.execute("UPDATE media_items SET is_installed=0 WHERE tg_document_id='101'")
    assert db.list_installed_pack_ids("42") == {"102"}


@pytest.mark.asyncio
async def test_telegram_metadata_copies_pack_hash_into_dataclass():
    from unittest.mock import AsyncMock

    from app.tg_user import TgUserClient

    client = object.__new__(TgUserClient)
    pack = SimpleNamespace(
        id=42, access_hash=99, short_name="testpack", title="Tests", count=2,
        hash=710,
    )
    client._client = AsyncMock(return_value=SimpleNamespace(sets=[pack]))
    results = await client.get_installed_sticker_sets()
    assert results[0].hash == 710


@pytest.mark.asyncio
async def test_two_syncs_skip_unchanged_pack_and_detect_same_count_replacement(monkeypatch):
    import sqlite3

    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(db._SCHEMA)
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)

    pack = SimpleNamespace(
        id=42, access_hash=77, hash=710,
        title="Tests", short_name="testpack", count=2,
    )

    def doc(id_):
        return SimpleNamespace(
            tg_document_id=id_, access_hash="88", file_reference=b"ref",
            mime_type="image/webp", file_ext=".webp",
            sticker_format="static", emoji="ok", set_meta=pack,
        )

    class Client:
        fetches = 0
        ids = ("101", "102")

        async def get_installed_sticker_sets(self):
            return [pack]

        async def get_sticker_set_documents(self, _pack):
            self.fetches += 1
            return [doc(id_) for id_ in self.ids]

        async def get_favorite_stickers(self):
            return []

        async def get_recent_stickers(self):
            return []

        async def get_saved_gifs(self):
            return []

    client = Client()
    await scanner._run_metadata_sync(None, client=client)
    assert client.fetches == 1
    assert db.get_app_state("installed_pack_hash:42") == "710:2"
    conn.execute("UPDATE media_items SET download_status='ok'")

    await scanner._run_metadata_sync(None, client=client)
    assert client.fetches == 1
    assert conn.execute(
        "SELECT COUNT(*) FROM media_items WHERE is_installed=1"
    ).fetchone()[0] == 2

    # Same pack length but changed Telegram content hash means re-fetch.
    pack.hash = 711
    client.ids = ("102", "103")
    await scanner._run_metadata_sync(None, client=client)
    assert client.fetches == 2
    assert db.get_app_state("installed_pack_hash:42") == "711:2"
    assert {
        row[0] for row in conn.execute(
            "SELECT tg_document_id FROM media_items WHERE is_installed=1"
        )
    } == {"102", "103"}
    assert conn.execute(
        "SELECT is_installed FROM media_items WHERE tg_document_id='101'"
    ).fetchone()[0] == 0
