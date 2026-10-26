from __future__ import annotations

import sqlite3

import numpy as np
import pytest


@pytest.fixture
def text_index(monkeypatch):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
            id INTEGER PRIMARY KEY, tg_document_id TEXT, media_kind TEXT,
            sticker_format TEXT, local_path TEXT, bot_file_id TEXT,
            bot_send_method TEXT, bot_cache_status TEXT, set_short_name TEXT,
            set_title TEXT, emoji TEXT, is_installed INTEGER, is_saved_gif INTEGER,
            is_favorite INTEGER, is_recent INTEGER,
            ocr_text TEXT, download_status TEXT
        );
        CREATE VIRTUAL TABLE media_ocr_fts USING fts5(
            ocr_text, content='media_items', content_rowid='id'
        );
        CREATE VIRTUAL TABLE media_fts USING fts5(
            set_title, set_short_name, emoji, content='media_items', content_rowid='id'
        );
    """)
    rows = [
        (1, "1", "мне очень плохо, помогите", "meme_one"),
        (2, "2", "это хорошие новости", "meme_two"),
        (3, "3", "чувствую себя превосходно", "meme_three"),
    ]
    for mid, doc, ocr, pack in rows:
        conn.execute(
            """INSERT INTO media_items
               (id,tg_document_id,media_kind,set_short_name,set_title,ocr_text,download_status)
               VALUES (?,?,'sticker',?,NULL,?,'ok')""",
            (mid, doc, pack, ocr),
        )
        conn.execute("INSERT INTO media_ocr_fts(rowid,ocr_text) VALUES (?,?)", (mid, ocr))
        conn.execute("INSERT INTO media_fts(rowid,set_short_name) VALUES (?,?)", (mid, pack))
    conn.commit()
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    yield conn
    conn.close()


def test_exact_ocr_search_survives_unavailable_embedding_model(text_index, monkeypatch):
    from app import config, search
    from app.errors import ModelNotInstalled

    def unavailable():
        raise ModelNotInstalled("missing model")

    monkeypatch.setattr(search, "_get_embedder", unavailable)
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    hits = search.search("очень плохо", top_k=3)
    assert hits and hits[0].media_id == 1
    assert hits[0].tg_document_id == "1"
    assert all(hit.media_id != 2 for hit in hits)


def test_text_only_search_handles_ocr_typo_without_models(text_index):
    from app.search import search_lexical

    hits = search_lexical("памагите", top_k=3)
    assert hits and hits[0].media_id == 1


def test_text_only_search_rejects_function_word_noise(text_index):
    from app.search import search_lexical

    assert search_lexical("я и в", top_k=10) == []
    assert search_lexical("плохо", top_k=0) == []


def test_qwen_text_vectors_work_when_image_model_is_missing(text_index, monkeypatch):
    from app import config, search
    from app.errors import ModelNotInstalled

    class FakeTextEmbedder:
        def model_id(self):
            return "qwen3-embedding-0.6b-q8"

        def embed_text(self, _query, *, is_query):
            assert is_query
            return np.array([1.0, 0.0], dtype=np.float32)

    metadata = {
        row["id"]: row for row in text_index.execute(
            "SELECT id,tg_document_id,media_kind,sticker_format,local_path,"
            "bot_file_id,bot_send_method,bot_cache_status,set_short_name,"
            "set_title,emoji,is_favorite,is_recent,ocr_text FROM media_items"
        )
    }
    cache = search._EmbedCache(
        count=0, text_count=3, media_ids=[],
        vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=[1, 2, 3],
        text_vecs=np.array([[0.95, 0.0], [0.10, 0.0], [0.05, 0.0]], dtype=np.float32),
        meta=metadata,
    )
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(
        search, "_get_embedder",
        lambda: (_ for _ in ()).throw(ModelNotInstalled("no image model")),
    )
    monkeypatch.setattr(search, "_get_text_embedder", lambda: FakeTextEmbedder())
    monkeypatch.setattr(search, "_load", lambda _name: cache)

    results = search.search("нужна поддержка", top_k=3)
    assert results and results[0].media_id == 1


def test_qwen_failure_still_returns_exact_ocr_results(text_index, monkeypatch):
    from app import config, search
    from app.errors import ModelNotInstalled

    def unavailable():
        raise ModelNotInstalled("model unavailable")

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", unavailable)
    monkeypatch.setattr(search, "_get_text_embedder", unavailable)
    assert search.search("очень плохо", top_k=3)[0].media_id == 1
