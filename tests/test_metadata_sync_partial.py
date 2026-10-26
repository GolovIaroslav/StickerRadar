from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_limited_metadata_sync_preserves_unvisited_installed_packs(monkeypatch):
    from app import scanner

    class FakeClient:
        async def get_installed_sticker_sets(self):
            return [SimpleNamespace(title="first", count=1), SimpleNamespace(title="second", count=1)]

        async def get_sticker_set_documents(self, pack):
            return [SimpleNamespace(tg_document_id=pack.title, set_meta=None)]

        async def get_favorite_stickers(self):
            return []

        async def get_recent_stickers(self):
            return []

        async def get_saved_gifs(self):
            return []

    seen = []
    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scanner.db, "get_conn", lambda: None)
    monkeypatch.setattr(scanner.db, "get_status_counts", lambda: dict(total=0, downloaded=0, previewed=0, embedded=0, failed=0))
    monkeypatch.setattr(scanner, "_upsert_sticker", lambda doc, **kw: seen.append(doc.tg_document_id))
    flags = []
    monkeypatch.setattr(scanner.db, "clear_stale_source_flags", lambda *args, **kwargs: flags.append((args, kwargs)))

    await scanner._run_metadata_sync(1, client=FakeClient())
    assert seen == ["first"]
    assert flags[0][1]["clear_installed"] is False

    await scanner._run_metadata_sync(None, client=FakeClient())
    assert flags[1][1]["clear_installed"] is True


def test_partial_source_flag_cleanup_preserves_unvisited_rows(monkeypatch):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE media_items(tg_document_id TEXT, is_installed INTEGER, is_favorite INTEGER, is_recent INTEGER, is_saved_gif INTEGER)")
    conn.executemany("INSERT INTO media_items VALUES (?, 1, 0, 0, 0)", [("first",), ("second",)])
    monkeypatch.setattr(db, "get_conn", lambda: conn)

    db.clear_stale_source_flags({"first"}, set(), set(), set(), clear_installed=False)
    assert conn.execute("SELECT SUM(is_installed) FROM media_items").fetchone()[0] == 2
    db.clear_stale_source_flags({"first"}, set(), set(), set())
    assert conn.execute("SELECT SUM(is_installed) FROM media_items").fetchone()[0] == 1
