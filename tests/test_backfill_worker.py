from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest


@pytest.fixture
def worker(monkeypatch, tmp_path):
    from app import config, db, scanner
    from scripts import backfill_embeddings

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MODEL_NAME", "google/embeddinggemma-2-gguf")
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(
        backfill_embeddings.shutil, "disk_usage",
        lambda _path: SimpleNamespace(free=6 * 1024 ** 3),
    )
    events = []
    monkeypatch.setattr(
        db, "mark_items_for_model",
        lambda model, *, limit: events.append(("mark", model, limit)) or limit,
    )
    monkeypatch.setattr(
        scanner, "_run_preview", lambda limit: events.append(("preview", limit)),
    )
    monkeypatch.setattr(
        scanner, "_run_embed",
        lambda limit, *, keep_previews: events.append(("embed", limit, keep_previews)),
    )
    monkeypatch.setattr(
        backfill_embeddings, "unload_shared_embedder",
        lambda: events.append(("unload",)),
    )
    monkeypatch.setattr(db, "close", lambda: events.append(("close",)))
    return backfill_embeddings, events


def test_backfill_stops_after_all_items_are_indexed(monkeypatch, worker):
    backfill, events = worker
    counts = iter((3, 1, 0))
    monkeypatch.setattr(backfill, "_remaining", lambda _model: next(counts))
    assert backfill.run(batch_size=2) == 0
    assert [event[0] for event in events] == [
        "mark", "preview", "embed",
        "mark", "preview", "embed", "unload", "close",
    ]
    assert events[2] == ("embed", 2, False)


def test_backfill_aborts_on_no_progress(monkeypatch, worker):
    backfill, events = worker
    monkeypatch.setattr(backfill, "_remaining", lambda _model: 2)
    with pytest.raises(RuntimeError, match="no progress"):
        backfill.run(batch_size=2)
    assert events[-2:] == [("unload",), ("close",)]


def test_backfill_stops_when_disk_is_low(monkeypatch, worker):
    backfill, events = worker
    monkeypatch.setattr(backfill, "_remaining", lambda _model: 10)
    monkeypatch.setattr(
        backfill.shutil, "disk_usage",
        lambda _path: SimpleNamespace(free=2 * 1024 ** 3),
    )
    with pytest.raises(RuntimeError, match="disk free"):
        backfill.run(batch_size=2)
    assert events == [("unload",), ("close",)]


def test_remaining_excludes_unrenderable_media(monkeypatch):
    from app import db
    from scripts import backfill_embeddings

    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE media_items (
          id INTEGER PRIMARY KEY, download_status TEXT, preview_status TEXT
        );
        CREATE TABLE media_frames (id INTEGER PRIMARY KEY, media_id INTEGER);
        CREATE TABLE frame_embeddings (
          frame_id INTEGER, model_name TEXT, PRIMARY KEY(frame_id,model_name)
        );
        INSERT INTO media_items VALUES
          (1,'ok','failed'),(2,'ok','ok'),(3,'ok','ok');
        INSERT INTO media_frames VALUES (11,2),(12,3);
        INSERT INTO frame_embeddings VALUES (12,'gemma');
    """)
    conn.executescript("""
        CREATE TABLE media_text_embeddings (
          media_id INTEGER, model_name TEXT, source_text TEXT
        );
        ALTER TABLE media_items ADD COLUMN ocr_status TEXT DEFAULT 'pending';
        ALTER TABLE media_items ADD COLUMN ocr_text TEXT DEFAULT '';
    """)
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    assert backfill_embeddings._remaining("gemma") == 1
    conn.close()
