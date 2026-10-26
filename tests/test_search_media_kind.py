from __future__ import annotations

import sqlite3

import numpy as np
import pytest


def _media(mid: int, kind: str) -> dict:
    return {
        "tg_document_id": str(mid), "media_kind": kind,
        "sticker_format": "static" if kind == "sticker" else None,
        "local_path": None, "bot_file_id": None,
        "bot_send_method": None, "bot_cache_status": "missing",
        "set_short_name": f"unique-{mid}", "set_title": None,
        "emoji": None, "is_favorite": False, "is_recent": False,
        "is_installed": kind == "sticker", "is_saved_gif": kind == "gif",
        "ocr_text": "",
    }


def test_gif_search_filters_candidates_before_global_ranking(monkeypatch):
    from app import config, search

    meta = {1: _media(1, "sticker"), 2: _media(2, "sticker"),
            3: _media(3, "sticker"), 4: _media(4, "gif")}
    cache = search._EmbedCache(
        count=4, text_count=0, media_ids=[1, 2, 3, 4],
        vecs=np.array([[0.91, 0], [0.87, 0], [0.83, 0], [0.79, 0]], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=meta,
    )

    class FakeEmbedder:
        model_name = "google/embeddinggemma-2-gguf"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    monkeypatch.setattr(search, "_get_embedder", FakeEmbedder)
    monkeypatch.setattr(search, "_load", lambda _name: cache)
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])

    assert [r.media_id for r in search.search("sleepy white cat", top_k=2)] == [1, 2]
    gifs = search.search("sleepy white cat", top_k=2, media_kind="gif")
    assert [r.media_id for r in gifs] == [4]
    stickers = search.search("sleepy white cat", top_k=4, media_kind="sticker")
    assert {r.media_id for r in stickers} == {1, 2, 3}


@pytest.fixture
def lexical_media(monkeypatch):
    from app import db

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE media_items(
            id INTEGER PRIMARY KEY, tg_document_id TEXT, media_kind TEXT,
            download_status TEXT, sticker_format TEXT, local_path TEXT,
            bot_file_id TEXT, bot_send_method TEXT, bot_cache_status TEXT,
            set_short_name TEXT, set_title TEXT, emoji TEXT,
            is_installed INTEGER, is_saved_gif INTEGER,
            is_favorite INTEGER, is_recent INTEGER, ocr_text TEXT
        );
        CREATE VIRTUAL TABLE media_ocr_fts USING fts5(
            ocr_text, content='media_items', content_rowid='id'
        );
        CREATE VIRTUAL TABLE media_fts USING fts5(
            set_title, set_short_name, emoji,
            content='media_items', content_rowid='id'
        );
        INSERT INTO media_items(id,tg_document_id,media_kind,download_status,
            bot_cache_status,is_installed,is_saved_gif,is_favorite,is_recent,ocr_text)
            VALUES(1,'1','sticker','ok','missing',1,0,0,0,'sleepy white cat'),
                  (2,'2','gif','ok','missing',0,1,0,0,'sleepy white cat');
        INSERT INTO media_ocr_fts(rowid,ocr_text)
            VALUES(1,'sleepy white cat'),(2,'sleepy white cat');
        INSERT INTO media_fts(rowid) VALUES (1),(2);
    """)
    monkeypatch.setattr(db, "get_conn", lambda: connection)
    yield connection
    connection.close()


def test_lexical_search_can_select_gifs_only(lexical_media):
    from app import search

    assert [r.media_id for r in search.search_lexical(
        "sleepy white cat", top_k=10, media_kind="gif"
    )] == [2]
    assert [r.media_id for r in search.search_lexical(
        "sleepy white cat", top_k=10, media_kind="sticker"
    )] == [1]


def test_invalid_media_kind_is_rejected_before_embedding():
    from app import search

    with pytest.raises(ValueError, match="media_kind"):
        search.search("cat", media_kind="image")


def test_gif_filter_survives_text_only_model_fallback(monkeypatch):
    from app import config, search
    from app.errors import EmbedError

    class MissingImage:
        def embed_text(self, _query):
            raise EmbedError("image model unavailable")

    class FakeText:
        def model_id(self):
            return "mock-qwen"

        def embed_text(self, _query, *, is_query):
            assert is_query
            return np.array([1, 0], dtype=np.float32)

    meta = {1: _media(1, "sticker"), 2: _media(2, "gif")}
    cache = search._EmbedCache(
        count=0, text_count=2, media_ids=[],
        vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=[1, 2],
        text_vecs=np.array([[0.9, 0], [0.7, 0]], dtype=np.float32),
        meta=meta,
    )
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", MissingImage)
    monkeypatch.setattr(search, "_get_text_embedder", FakeText)
    monkeypatch.setattr(search, "_load", lambda _name: cache)
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])

    hits = search.search("white cat", top_k=5, media_kind="gif")
    assert [hit.media_id for hit in hits] == [2]


def test_gif_filter_survives_fts_only_fallback(monkeypatch, lexical_media):
    from app import config, search
    from app.errors import EmbedError

    class MissingImage:
        def embed_text(self, _query):
            raise EmbedError("image model unavailable")

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    monkeypatch.setattr(search, "_get_embedder", MissingImage)
    assert [r.media_id for r in search.search(
        "sleepy white cat", top_k=10, media_kind="gif"
    )] == [2]


def test_current_only_hides_unsaved_gifs_and_removed_stickers(monkeypatch):
    from app import config, search

    meta = {1: _media(1, "gif"), 2: _media(2, "gif"),
            3: _media(3, "sticker"), 4: _media(4, "sticker")}
    meta[1]["is_saved_gif"] = False
    meta[3]["is_installed"] = False
    meta[3]["is_recent"] = True
    meta[4]["is_installed"] = False
    cache = search._EmbedCache(
        count=4, text_count=0, media_ids=[1, 2, 3, 4],
        vecs=np.array([[0.9, 0], [0.8, 0], [0.7, 0], [0.6, 0]], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=meta,
    )

    class FakeEmbedder:
        model_name = "mock-current"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    monkeypatch.setattr(search, "_get_embedder", FakeEmbedder)
    monkeypatch.setattr(search, "_load", lambda _name: cache)
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])

    assert [r.media_id for r in search.search(
        "cat", top_k=10, media_kind="gif"
    )] == [1, 2]
    assert [r.media_id for r in search.search(
        "cat", top_k=10, media_kind="gif", active_only=True
    )] == [2]
    assert [r.media_id for r in search.search(
        "cat", top_k=10, media_kind="sticker", active_only=True
    )] == [3]


def test_current_only_survives_qwen_fallback(monkeypatch):
    from app import config, search
    from app.errors import EmbedError

    class MissingImage:
        def embed_text(self, _query):
            raise EmbedError("image unavailable")

    class FakeText:
        def model_id(self):
            return "mock-qwen"

        def embed_text(self, _query, *, is_query):
            return np.array([1.0, 0.0], dtype=np.float32)

    meta = {1: _media(1, "gif"), 2: _media(2, "gif")}
    meta[1]["is_saved_gif"] = False
    cache = search._EmbedCache(
        count=0, text_count=2, media_ids=[], vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=[1, 2],
        text_vecs=np.array([[0.9, 0], [0.7, 0]], dtype=np.float32),
        meta=meta,
    )
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", MissingImage)
    monkeypatch.setattr(search, "_get_text_embedder", FakeText)
    monkeypatch.setattr(search, "_load", lambda _name: cache)
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])
    assert [r.media_id for r in search.search(
        "cat", top_k=10, media_kind="gif", active_only=True
    )] == [2]
