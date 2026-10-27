"""OCR-script rescue must recover letter confusables, not invent word matches."""
from __future__ import annotations

import sqlite3

import pytest


@pytest.fixture
def mixed_ocr_index(monkeypatch):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
            id INTEGER PRIMARY KEY, tg_document_id TEXT, media_kind TEXT,
            sticker_format TEXT, local_path TEXT, bot_file_id TEXT,
            bot_send_method TEXT, bot_cache_status TEXT, set_short_name TEXT,
            set_title TEXT, emoji TEXT, is_installed INTEGER, is_saved_gif INTEGER,
            is_favorite INTEGER, is_recent INTEGER, ocr_text TEXT, download_status TEXT
        );
        CREATE VIRTUAL TABLE media_ocr_fts USING fts5(
            ocr_text, content='media_items', content_rowid='id'
        );
        CREATE VIRTUAL TABLE media_fts USING fts5(
            set_title, set_short_name, emoji,
            content='media_items', content_rowid='id'
        );
    """)
    rows = {
        101: "привет друг",
        102: "привeт я коза",      # Latin e inside Cyrillic OCR
        103: "cyka",
        104: "сука",
        105: "вот",              # Do not match Latin bot
        106: "bot",
        107: "вас",              # Do not match Latin bac
        108: "bac",
        109: "мне плохо",
        110: "те плoxo",         # Latin oxo inside Cyrillic OCR
        111: "плохошутишь",      # Prefix, not an exact normalized token
        112: "привет",           # Inactive sticker
    }
    for mid, ocr in rows.items():
        conn.execute(
            """INSERT INTO media_items
                (id,tg_document_id,media_kind,set_short_name,
                 ocr_text,is_installed,is_saved_gif,is_favorite,is_recent,
                 download_status)
               VALUES (?,?,'sticker',?,?,?,0,0,0,'ok')""",
            (mid, str(mid), f"pack_{mid}", ocr, int(mid != 112)),
        )
        conn.execute("INSERT INTO media_ocr_fts(rowid,ocr_text) VALUES (?,?)", (mid, ocr))
        conn.execute(
            "INSERT INTO media_fts(rowid,set_short_name) VALUES (?,?)",
            (mid, f"pack_{mid}"),
        )
    conn.commit()
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    yield conn
    conn.close()


@pytest.mark.parametrize(
    ("query", "literal", "rescued", "forbidden"),
    [
        ("привeт", 102, 101, (112, 103)),
        ("плoxo", 110, 109, (111,)),
        ("cyka", 103, 104, (105, 107)),
    ],
)
def test_lexical_recovers_exact_normalized_ocr_words(
    mixed_ocr_index, query, literal, rescued, forbidden,
):
    from app.search import search_lexical

    results = search_lexical(query, top_k=30, active_only=True)
    ids = [r.media_id for r in results]
    assert ids[0] == literal
    assert rescued in ids
    assert all(mid not in ids for mid in forbidden)


@pytest.mark.parametrize(
    ("query", "actual", "forbidden"),
    [
        ("bot", 106, 105),
        ("bac", 108, 107),
    ],
)
def test_lexical_does_not_confuse_pure_latin_and_russian_words(
    mixed_ocr_index, query, actual, forbidden,
):
    from app.search import search_lexical

    ids = [r.media_id for r in search_lexical(query, top_k=30, active_only=True)]
    assert ids[0] == actual
    assert forbidden not in ids


def test_no_new_fuzzy_matches_for_stopwords(mixed_ocr_index):
    from app.search import search_lexical

    assert search_lexical("как и в", top_k=30, active_only=True) == []


def test_normalized_rescue_does_not_remove_existing_fuzzy_fallback(
    mixed_ocr_index,
):
    from app.search import search_lexical

    # No literal FTS hit for this alternate mixed spelling. Existing fuzzy
    # matching must still include the inflected/merged prefix candidate.
    ids = [
        hit.media_id for hit in
        search_lexical("плoхo", top_k=30, active_only=True)
    ]
    assert 109 in ids
    assert 111 in ids
    assert ids.index(109) < ids.index(111)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("cyka", "сука", True),
        ("сука", "cyka", True),
        ("привeт", "привет", True),
        ("плoxo", "плохо", True),
        ("hello", "hеllo", True),
        ("bot", "вот", False),
        ("вот", "bot", False),
        ("bac", "вас", False),
        ("вас", "bac", False),
    ],
)
def test_cross_script_token_gate_has_negative_and_positive_controls(
    left, right, expected,
):
    from app.search import _ocr_script_pair_allowed

    assert _ocr_script_pair_allowed(left, right) is expected


def test_mixed_script_multitoken_rescue_requires_all_content_words(
    mixed_ocr_index,
):
    from app.search import _ocr_confusable_fts_matches

    metadata = {
        row["id"]: row for row in mixed_ocr_index.execute(
            "SELECT id, ocr_text FROM media_items WHERE is_installed=1"
        )
    }
    # This precise additional lane requires both words. The normal OR FTS
    # lane may still show a partial match further down in the final results.
    assert _ocr_confusable_fts_matches(
        "привeт друг", metadata, set(metadata),
    ) == [101]


@pytest.mark.parametrize(
    ("query", "literal", "rescued", "forbidden"),
    [
        ("привет", 101, 102, (112, 106)),
        ("сука", 104, 103, (106, 108)),
        ("вот", 105, None, (106,)),
        ("вас", 107, None, (108,)),
    ],
)
def test_reverse_script_rescue_preserves_literal_priority(
    mixed_ocr_index, query, literal, rescued, forbidden,
):
    from app.search import search_lexical

    ids = [x.media_id for x in search_lexical(query, 30, active_only=True)]
    assert ids[0] == literal
    if rescued is not None:
        assert rescued in ids
    assert all(mid not in ids for mid in forbidden)


def test_reverse_script_rescue_requires_all_meaningful_words(mixed_ocr_index):
    from app.search import _ocr_reverse_confusable_matches

    metadata = {
        r["id"]: r for r in mixed_ocr_index.execute(
            "SELECT id, ocr_text FROM media_items WHERE is_installed=1"
        )
    }
    assert _ocr_reverse_confusable_matches("привет друг", metadata, set(metadata)) == []


def _add_typo_fixture(conn, mid: int, ocr: str) -> None:
    conn.execute(
        """INSERT INTO media_items
           (id,tg_document_id,media_kind,set_short_name,ocr_text,
            is_installed,is_saved_gif,is_favorite,is_recent,download_status)
           VALUES (?,?,'sticker',?,?,1,0,0,0,'ok')""",
        (mid, str(mid), f"typo_{mid}", ocr),
    )
    conn.execute(
        "INSERT INTO media_ocr_fts(rowid,ocr_text) VALUES (?,?)", (mid, ocr)
    )
    conn.execute(
        "INSERT INTO media_fts(rowid,set_short_name) VALUES (?,?)",
        (mid, f"typo_{mid}"),
    )
    conn.commit()


@pytest.mark.parametrize(
    ("typo", "caption"),
    [
        ("грпупу", "группу"),
        ("пораьнше", "пораньше"),
        ("пиштие", "пишите"),
    ],
)
def test_single_word_internal_typo_rescued_after_empty_fts(
    mixed_ocr_index, typo, caption,
):
    from app.search import search_lexical

    _add_typo_fixture(mixed_ocr_index, 120, caption)
    ids = [r.media_id for r in search_lexical(typo, 30, active_only=True)]
    assert 120 in ids[:10]


def test_literal_fts_blocks_weak_edit_distance_override(mixed_ocr_index):
    from app.search import search_lexical

    _add_typo_fixture(mixed_ocr_index, 120, "группу")
    _add_typo_fixture(mixed_ocr_index, 121, "грпупу")
    ids = [r.media_id for r in search_lexical("грпупу", 30, active_only=True)]
    assert ids[0] == 121
    assert 120 not in ids


def test_typo_prefix_rescue_requires_one_long_word(mixed_ocr_index):
    from app.search import _ocr_one_edit_fts_matches

    _add_typo_fixture(mixed_ocr_index, 120, "группу")
    meta = {
        r["id"]: r for r in mixed_ocr_index.execute(
            "SELECT id,ocr_text FROM media_items WHERE is_installed=1"
        )
    }
    assert not _ocr_one_edit_fts_matches("грпуп", meta, set(meta))
    assert _ocr_one_edit_fts_matches("не грпупу", meta, set(meta))
    assert not _ocr_one_edit_fts_matches("грпупу привет", meta, set(meta))
    assert not _ocr_one_edit_fts_matches("грпума", meta, set(meta))


def test_one_edit_gate_rejects_two_typos_and_identical_words():
    from app.search import _ocr_within_one_edit

    assert _ocr_within_one_edit("привте", "привет")  # adjacent swap
    assert _ocr_within_one_edit("памогите", "помогите")  # substitution
    assert _ocr_within_one_edit("помоги", "помогит")  # insertion
    assert not _ocr_within_one_edit("памагите", "помогите")  # two changes
    assert not _ocr_within_one_edit("привет", "привет")  # not an edit
    assert not _ocr_within_one_edit("привет", "превед")  # multiple changes


def test_hybrid_full_search_uses_bounded_one_edit_when_fts_empty(
    mixed_ocr_index, monkeypatch,
):
    import numpy as np

    from app import config, search

    _add_typo_fixture(mixed_ocr_index, 120, "группу")
    metadata = {
        r["id"]: r for r in mixed_ocr_index.execute(
            "SELECT * FROM media_items WHERE is_installed=1 ORDER BY id"
        )
    }
    others = sorted(mid for mid in metadata if mid != 120)
    ids = others + [120]

    def matrix_scores(scores):
        return np.array(
            [[value, np.sqrt(1.0 - value * value)] for value in scores],
            dtype=np.float32,
        )

    image_scores = [0.78 - i * 0.015 for i in range(len(others))] + [0.56]
    text_scores = [0.61 - i * 0.014 for i in range(len(others))] + [0.45]
    image_cache = search._EmbedCache(
        count=len(ids), text_count=0, media_ids=ids,
        vecs=matrix_scores(image_scores),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=metadata,
    )
    text_cache = search._EmbedCache(
        count=0, text_count=len(ids), media_ids=[],
        vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=ids, text_vecs=matrix_scores(text_scores),
        meta=metadata,
    )

    class FakeImageEmbedder:
        model_name = "google/embeddinggemma-2-gguf"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    class FakeTextEmbedder:
        def model_id(self):
            return "test-text"

        def embed_text(self, _query, *, is_query):
            assert is_query
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", FakeImageEmbedder)
    monkeypatch.setattr(search, "_get_text_embedder", FakeTextEmbedder)
    monkeypatch.setattr(
        search, "_load",
        lambda model: text_cache if model == "test-text" else image_cache,
    )

    one_edit = search._ocr_one_edit_fts_matches
    monkeypatch.setattr(search, "_ocr_one_edit_fts_matches", lambda *_: [])
    before = [r.media_id for r in search.search("грпупу", top_k=20)]
    monkeypatch.setattr(search, "_ocr_one_edit_fts_matches", one_edit)
    after = [r.media_id for r in search.search("грпупу", top_k=20)]

    assert before.index(120) >= 10
    assert after.index(120) < 10
    assert after.index(120) < before.index(120)
    assert after[0] != 120  # a typo must not always win top1


def test_hybrid_exact_ocr_is_not_overridden_by_one_edit_lane(
    mixed_ocr_index, monkeypatch,
):
    import numpy as np

    from app import config, search

    class Fake:
        model_name = "google/embeddinggemma-2-gguf"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    meta = {
        row["id"]: row for row in
        mixed_ocr_index.execute("SELECT * FROM media_items WHERE is_installed=1")
    }
    ids = list(meta)
    cache = search._EmbedCache(
        count=len(ids), text_count=0, media_ids=ids,
        vecs=np.tile([0.9, 0.4358899], (len(ids), 1)).astype(np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=meta,
    )
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    monkeypatch.setattr(search, "_get_embedder", Fake)
    monkeypatch.setattr(search, "_load", lambda _: cache)
    def refuse(*_args):
        raise AssertionError("Do not run typo lane when there is exact OCR FTS")
    monkeypatch.setattr(search, "_ocr_one_edit_fts_matches", refuse)
    results = search.search("привет", top_k=20)
    assert results and results[0].media_id in (101, 102)
