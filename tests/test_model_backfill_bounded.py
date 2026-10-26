from __future__ import annotations

import sqlite3
from types import SimpleNamespace


def test_mark_model_backfill_limits_changes_to_one_item(monkeypatch, tmp_path):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
          id INTEGER PRIMARY KEY, local_path TEXT,
          download_status TEXT, preview_status TEXT,
          embed_status TEXT, updated_at TEXT
        );
        CREATE TABLE media_frames (
          id INTEGER PRIMARY KEY, media_id INTEGER, preview_path TEXT
        );
        CREATE TABLE frame_embeddings (
          frame_id INTEGER, model_name TEXT,
          PRIMARY KEY (frame_id, model_name)
        );
    """)
    media = tmp_path / "exists.webp"
    media.write_bytes(b"source")
    for mid in (1, 2):
        conn.execute(
            "INSERT INTO media_items VALUES (?,?,'ok','ok','ok',NULL)",
            (mid, str(media)),
        )
        conn.execute("INSERT INTO media_frames VALUES (?,?,?)", (mid, mid, "missing"))
        conn.execute(
            "INSERT INTO frame_embeddings VALUES (?,'siglip2')", (mid,)
        )
    conn.commit()
    conn.executescript("""
        CREATE TABLE media_text_embeddings (
          media_id INTEGER, model_name TEXT, source_text TEXT
        );
        ALTER TABLE media_items ADD COLUMN ocr_status TEXT DEFAULT 'pending';
        ALTER TABLE media_items ADD COLUMN ocr_text TEXT DEFAULT '';
    """)
    monkeypatch.setattr(db, "get_conn", lambda: conn)

    assert db.mark_items_for_model("embeddinggemma2", limit=1) == 1
    assert [tuple(row) for row in conn.execute(
        "SELECT preview_status,embed_status FROM media_items ORDER BY id"
    )] == [("pending", "pending"), ("ok", "ok")]
    assert conn.execute(
        "SELECT count(*) FROM frame_embeddings WHERE model_name='siglip2'"
    ).fetchone()[0] == 2
    conn.close()


def test_permanent_preview_failure_does_not_block_backfill(monkeypatch, tmp_path):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE media_items (
          id INTEGER PRIMARY KEY, local_path TEXT,
          download_status TEXT, preview_status TEXT,
          embed_status TEXT, updated_at TEXT
        );
        CREATE TABLE media_frames (
          id INTEGER PRIMARY KEY, media_id INTEGER, preview_path TEXT
        );
        CREATE TABLE frame_embeddings (
          frame_id INTEGER, model_name TEXT,
          PRIMARY KEY (frame_id, model_name)
        );
    """)
    media = tmp_path / "source.webp"
    media.write_bytes(b"source")
    conn.execute(
        "INSERT INTO media_items VALUES (1,?,'ok','failed','pending',NULL)",
        (str(media),),
    )
    conn.execute(
        "INSERT INTO media_items VALUES (2,?,'ok','ok','ok',NULL)",
        (str(media),),
    )
    conn.execute(
        "INSERT INTO media_frames VALUES (2,2,'missing-preview.png')"
    )
    conn.executescript("""
        CREATE TABLE media_text_embeddings (
          media_id INTEGER, model_name TEXT, source_text TEXT
        );
        ALTER TABLE media_items ADD COLUMN ocr_status TEXT DEFAULT 'pending';
        ALTER TABLE media_items ADD COLUMN ocr_text TEXT DEFAULT '';
    """)
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    assert db.mark_items_for_model("embeddinggemma2", limit=1) == 1
    assert [tuple(row) for row in conn.execute(
        "SELECT preview_status,embed_status FROM media_items ORDER BY id"
    )] == [("failed", "pending"), ("pending", "pending")]
    conn.close()


def test_sync_embed_regenerates_preview_and_requeues_only_limit(monkeypatch):
    from app import __main__ as main
    from app import config, db, scanner

    events = []
    monkeypatch.setattr(main, "_apply_profile", lambda _args: None)
    monkeypatch.setattr(config, "require_login_config", lambda: None)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", False)
    monkeypatch.setattr(db, "get_conn", lambda: None)
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr(
        db, "mark_items_for_model",
        lambda model, *, limit=None: events.append(("requeue", model, limit)) or 2,
    )
    monkeypatch.setattr(scanner, "_run_preview", lambda limit: events.append(("preview", limit)))
    monkeypatch.setattr(
        scanner, "_run_embed",
        lambda limit, *, keep_previews=False: events.append(("embed", limit, keep_previews)),
    )

    main.cmd_sync(SimpleNamespace(
        metadata=False, download=False, preview=False,
        ocr=False, embed=True, ocr_text_embed=False,
        text_embed_backfill=False, reocr=False, reindex=False,
        limit=2, yes=True, frames=None, profile=None,
        keep_previews=False,
    ))
    assert events == [
        ("requeue", config.MODEL_NAME, 2),
        ("preview", 2),
        ("embed", 2, False),
    ]
