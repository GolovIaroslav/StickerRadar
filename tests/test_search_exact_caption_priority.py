from __future__ import annotations

import sqlite3

import numpy as np
import pytest


@pytest.fixture
def repeated_caption_pack(monkeypatch):
    from app import config, db, search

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
            set_title, set_short_name, emoji,
            content='media_items', content_rowid='id'
        );
    """)
    for mid in range(1, 10):
        text = "stjckers " * (4 if mid == 9 else 6)
        conn.execute(
            "INSERT INTO media_items (id,tg_document_id,media_kind,"
            "set_short_name,is_favorite,is_recent,ocr_text,download_status)"
            " VALUES (?,?, 'sticker', 'same-pack',0,0,?,'ok')",
            (mid, str(mid), text.strip()),
        )
        conn.execute("INSERT INTO media_ocr_fts(rowid,ocr_text) VALUES (?,?)", (mid, text))
        conn.execute("INSERT INTO media_fts(rowid,set_short_name) VALUES (?,'same-pack')", (mid,))
    conn.commit()
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    metadata = {
        row["id"]: row for row in conn.execute("SELECT * FROM media_items")
    }
    cache = search._EmbedCache(
        count=9, text_count=0,
        media_ids=list(metadata),
        vecs=np.tile([0.75, 0.6614378], (9, 1)).astype(np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=metadata,
    )

    class ImageEmbedder:
        model_name = "mock-image"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(search, "_get_embedder", ImageEmbedder)
    monkeypatch.setattr(search, "_load", lambda _model: cache)
    yield conn
    conn.close()


def test_repeated_words_find_full_exact_caption_instead_of_pack_cap(
    repeated_caption_pack,
):
    from app import search

    query = "stjckers stjckers stjckers stjckers"
    lexical = search.search_lexical(query, top_k=10)
    semantic = search.search(query, top_k=10)
    assert lexical and lexical[0].media_id == 9
    assert semantic and semantic[0].media_id == 9


def test_short_common_phrases_receive_no_exact_caption_priority():
    from app import search

    assert search._ocr_phrase_bonus("я не", "я не хочу") == 0.0
    assert search._ocr_phrase_bonus("пятница", "пятница") == 0.0
    assert search._ocr_phrase_bonus(
        "разговаривай без матов", "разговаривай без матов дуралей"
    ) > 0.0
    assert search._ocr_phrase_bonus(
        "разговаривай без матов дуралей", "разговаривай без матов дуралей"
    ) > search._ocr_phrase_bonus(
        "разговаривай без матов", "разговаривай без матов дуралей"
    )


def test_qwen_only_fallback_keeps_full_ocr_caption_above_semantic_noise(
    repeated_caption_pack, monkeypatch,
):
    from app import config, search

    metadata = {
        row["id"]: row for row in repeated_caption_pack.execute(
            "SELECT * FROM media_items"
        )
    }
    cache = search._EmbedCache(
        count=0, text_count=9,
        media_ids=[], vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=list(metadata),
        text_vecs=np.array(
            [[1.0 - 0.08 * mid, 0.0] for mid in metadata], dtype=np.float32
        ),
        meta=metadata,
    )

    class FakeQwen:
        def model_id(self):
            return "mock-qwen"

        def embed_text(self, _query, *, is_query):
            assert is_query
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_text_embedder", FakeQwen)
    monkeypatch.setattr(search, "_load", lambda _model: cache)

    hits = search._search_without_image_model(
        "stjckers stjckers stjckers stjckers", top_k=9
    )
    assert hits and hits[0].media_id == 9



def test_meaningful_short_complete_ocr_phrase_has_priority():
    from app import search

    assert search._ocr_phrase_bonus("мне плохо", "мне плохо") == 1.0
    assert search._ocr_phrase_bonus("я не", "я не") == 0.0
    assert search._ocr_phrase_bonus("мне плохо", "мне плохо сегодня") == 0.0
