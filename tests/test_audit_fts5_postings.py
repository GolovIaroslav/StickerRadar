"""External-content FTS5 checks must detect stale postings even with equal row counts."""
from __future__ import annotations

import sqlite3

import pytest

from scripts.audit_fts5_postings import audit


def make_db(tmp_path):
    file = tmp_path / "snapshot.sqlite"
    with sqlite3.connect(file) as con:
        con.executescript(
            "CREATE TABLE media_items("
            "id INTEGER PRIMARY KEY, set_title TEXT, set_short_name TEXT,"
            "emoji TEXT, ocr_text TEXT);"
            "CREATE VIRTUAL TABLE media_fts USING fts5("
            "set_title,set_short_name,emoji,content=media_items,content_rowid=id);"
            "CREATE VIRTUAL TABLE media_ocr_fts USING fts5("
            "ocr_text,content=media_items,content_rowid=id);"
            "INSERT INTO media_items VALUES(1,'funny','pack','haha','привет мир');"
            "INSERT INTO media_fts(rowid,set_title,set_short_name,emoji)"
            "VALUES(1,'funny','pack','haha');"
            "INSERT INTO media_ocr_fts(rowid,ocr_text) VALUES(1,'привет мир');"
        )
    return file


def test_consistent_fts_postings_read_only(tmp_path):
    p=make_db(tmp_path)
    before=p.read_bytes()
    result=audit(p)
    assert result["valid"]
    assert all(x["consistent"] for x in result["fts"].values())
    assert p.read_bytes()==before


def test_external_content_change_detected_with_same_row_counts(tmp_path):
    p=make_db(tmp_path)
    with sqlite3.connect(p) as con:
        con.execute("UPDATE media_items SET ocr_text='new secret' WHERE id=1")
    # Plain non-MATCH content reads reflect source, not postings.
    with sqlite3.connect(p) as con:
        assert con.execute("SELECT ocr_text FROM media_ocr_fts").fetchone()[0]=="new secret"
        assert con.execute("SELECT count(*) FROM media_ocr_fts").fetchone()[0]==1
    result=audit(p)
    assert not result["valid"]
    assert result["fts"]["media_fts"]["consistent"]
    assert not result["fts"]["media_ocr_fts"]["consistent"]


def test_missing_posting_detected_even_if_content_count_matches(tmp_path):
    p=make_db(tmp_path)
    with sqlite3.connect(p) as con:
        con.execute("INSERT INTO media_fts(media_fts) VALUES('delete-all')")
    assert not audit(p)["fts"]["media_fts"]["consistent"]


def test_non_fts_table_rejected(tmp_path):
    p=tmp_path/"wrong.sqlite"
    with sqlite3.connect(p) as con:
        con.execute("CREATE TABLE media_fts(id integer)")
        con.execute("CREATE TABLE media_ocr_fts(id integer)")
    with pytest.raises(ValueError,match="expected FTS5"):
        audit(p)
