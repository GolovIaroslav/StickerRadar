"""Audit all binary vectors and OCR source provenance, not one example only."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from scripts.audit_embedding_index_contract import audit_vectors, inspect


def fake_db(root: Path):
    db = root / "mini.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            "CREATE TABLE media_items(id integer primary key, ocr_text text);"
            "CREATE TABLE media_frames(id integer primary key);"
            "CREATE TABLE frame_embeddings(model_name text,dim integer,vector blob);"
            "CREATE TABLE media_text_embeddings"
            "(model_name text,dim integer,vector blob,source_text text,media_id integer);"
            "CREATE TABLE media_fts(id integer);"
            "CREATE TABLE media_ocr_fts(id integer);"
        )
        conn.execute("INSERT INTO media_items VALUES(1,'hello')")
        conn.execute("INSERT INTO media_frames VALUES(1)")
        conn.execute("INSERT INTO media_fts VALUES(1)")
        conn.execute("INSERT INTO media_ocr_fts VALUES(1)")
        unit = np.zeros(768, dtype="<f4")
        unit[4] = 1
        tunit = np.zeros(1024, dtype="<f4")
        tunit[20] = 1
        conn.execute("INSERT INTO frame_embeddings VALUES(?,?,?)",
                     ("google/embeddinggemma-2-gguf", 768, unit.tobytes()))
        conn.execute("INSERT INTO media_text_embeddings VALUES(?,?,?,?,?)",
                     ("qwen3-embedding-0.6b-q8",1024,tunit.tobytes(),"hello",1))
    return db


def test_valid_snapshot_read_only(tmp_path):
    db = fake_db(tmp_path)
    before = db.read_bytes()
    report = inspect(db)
    assert report["valid"]
    assert report["issues"] == []
    assert report["frame_models"]["google/embeddinggemma-2-gguf"]["count"] == 1
    assert report["text_models"]["qwen3-embedding-0.6b-q8"]["count"] == 1
    assert report["tables"]["media_items"] == 1
    assert report["stale_text_sources"] == {}
    assert db.read_bytes() == before


@pytest.mark.parametrize("mutation,issue", [
    ("dimension", "unexpected_dimension"),
    ("blob", "malformed_blob"),
    ("nan", "non_finite"),
    ("scale", "non_unit"),
    ("wrong_model", "unexpected_dimension"),
])
def test_vector_errors_are_reported(tmp_path, mutation, issue):
    db = fake_db(tmp_path)
    with sqlite3.connect(db) as conn:
        if mutation == "dimension":
            conn.execute("UPDATE frame_embeddings SET dim=1024")
        elif mutation == "blob":
            conn.execute("UPDATE frame_embeddings SET vector=?", (b"123",))
        elif mutation == "nan":
            v = np.zeros(768, dtype="<f4")
            v[0] = float("nan")
            conn.execute("UPDATE frame_embeddings SET vector=?", (v.tobytes(),))
        elif mutation == "scale":
            v = np.zeros(768, dtype="<f4")
            v[0] = 2
            conn.execute("UPDATE frame_embeddings SET vector=?", (v.tobytes(),))
        elif mutation == "wrong_model":
            conn.execute(
                "UPDATE frame_embeddings SET model_name='qwen3-embedding-0.6b-q8'"
            )
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        frame = audit_vectors(conn, "frame_embeddings")
    assert any(values[issue] for values in frame.values())
    assert inspect(db)["valid"] is False


def test_stale_text_or_fts_mismatch_detected(tmp_path):
    db = fake_db(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE media_items SET ocr_text='different'")
        conn.execute("DELETE FROM media_ocr_fts")
    report = inspect(db)
    assert report["valid"] is False
    assert report["stale_text_sources"] == {"qwen3-embedding-0.6b-q8": 1}
    assert any(row[:2] == ("fts", "ocr") for row in report["issues"])
