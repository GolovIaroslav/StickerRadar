"""Full-corpus OCR discovery is offline and does not imply reply suitability."""
import sqlite3

import pytest

from scripts.reply_full_corpus_ocr import discover_ocr_candidates


@pytest.fixture
def ocr_db():
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE media_items (
            id INTEGER PRIMARY KEY, media_kind TEXT, download_status TEXT,
            is_installed INTEGER, is_favorite INTEGER, is_recent INTEGER,
            set_short_name TEXT, ocr_text TEXT
        );
        CREATE VIRTUAL TABLE media_ocr_fts USING fts5(
            ocr_text, content=media_items, content_rowid=id
        );
    """)
    cases = (
        (1, "sticker", "ok", 1, 0, 0, "alpha", "Я полностью согласен"),
        (2, "sticker", "ok", 1, 0, 0, "alpha", "согласна"),
        (3, "sticker", "ok", 1, 0, 0, "alpha", "согласие"),
        (4, "sticker", "ok", 1, 0, 0, "alpha", "согласимся"),
        (5, "sticker", "ok", 1, 0, 0, "alpha", "согласиться"),
        (6, "sticker", "ok", 1, 0, 0, "beta", "несогласие"),
        (7, "sticker", "ok", 0, 0, 0, "gamma", "полностью согласен"),
        (8, "gif", "ok", 1, 0, 0, "gamma", "полностью согласен"),
        (9, "sticker", "failed", 1, 0, 0, "gamma", "полностью согласен"),
        (10, "sticker", "ok", 1, 0, 0, "delta", "спокойной ночи"),
        (11, "sticker", "ok", 1, 0, 0, "delta", "спокойной ночи"),
    )
    con.executemany("INSERT INTO media_items VALUES (?, ?, ?, ?, ?, ?, ?, ?)", cases)
    con.execute("INSERT INTO media_ocr_fts(media_ocr_fts) VALUES ('rebuild')")
    con.commit()
    con.execute("PRAGMA query_only = ON")
    yield con
    con.close()


def test_finds_conjugated_ocr_and_respects_pack_cap(ocr_db):
    got = discover_ocr_candidates(ocr_db, ("согласиться с шуткой",), limit=10)
    assert 2 in got and any(x in got for x in (3, 4, 5))
    assert len([x for x in got if x in {1, 2, 3, 4, 5}]) <= 3
    assert 7 not in got and 8 not in got and 9 not in got


def test_exclusions_and_no_self_reply(ocr_db):
    got = discover_ocr_candidates(
        ocr_db, ("спокойной ночи",), exclude_ids=frozenset({10}), limit=4
    )
    assert got == (11,)
    assert 10 not in got


def test_sensitive_held_back_ids_excluded(ocr_db):
    got = discover_ocr_candidates(
        ocr_db, ("согласие",), exclude_ids=frozenset({1, 2, 3, 4, 5, 6}),
        limit=12,
    )
    assert got == ()


def test_unreadable_or_generic_query_abstains(ocr_db):
    for query in ("", "!!", "в и на к ты", "a a 123 2", "' OR 1=1 --"):
        assert discover_ocr_candidates(ocr_db, (query,)) == ()


def test_no_mutations_to_read_only_source(ocr_db):
    before = ocr_db.execute("SELECT count(*) FROM media_items").fetchone()
    assert discover_ocr_candidates(ocr_db, ("согласие",))
    assert ocr_db.execute("PRAGMA query_only").fetchone()[0] == 1
    assert ocr_db.execute("SELECT count(*) FROM media_items").fetchone() == before


def test_requires_query_only_connection(ocr_db):
    ocr_db.execute("PRAGMA query_only=OFF")
    with pytest.raises(ValueError, match="read-only"):
        discover_ocr_candidates(ocr_db, ("согласие",))


@pytest.mark.parametrize("queries,limit,pack_cap", [
    (["согласен"], 3, 2),
    (("согласен",), 0, 2),
    (("согласен",), 3, 0),
    (("согласен",), 3, True),
])
def test_malformed_parameters_fail_closed(ocr_db, queries, limit, pack_cap):
    with pytest.raises(ValueError):
        discover_ocr_candidates(ocr_db, queries, limit=limit, pack_cap=pack_cap)


def test_duplicate_and_unicode_fts_escaping(ocr_db):
    got = discover_ocr_candidates(
        ocr_db, ("\"согласен\" MATCH OR", "согласен"),
        limit=4, pack_cap=2,
    )
    assert len(got) == len(set(got))
    assert all(type(x) is int for x in got)
