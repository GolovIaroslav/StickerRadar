"""SQLite schema initialization must survive simultaneous first-time readers."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_parallel_first_connections_do_not_lock_schema(tmp_path, monkeypatch):
    from app import config, db

    db.close()
    original_connect = db.sqlite3.connect
    original_migrate = db._migrate

    def short_timeout_connect(*args, **kwargs):
        kwargs.setdefault("timeout", 0.02)
        return original_connect(*args, **kwargs)

    def delayed_migrate(conn):
        time.sleep(0.025)
        return original_migrate(conn)

    monkeypatch.setattr(db.sqlite3, "connect", short_timeout_connect)
    monkeypatch.setattr(db, "_migrate", delayed_migrate)

    for iteration in range(3):
        monkeypatch.setattr(config, "DB_PATH", tmp_path / f"cold-{iteration}.sqlite")
        barrier = threading.Barrier(10)

        def reader(_index):
            try:
                barrier.wait(timeout=10)
                conn = db.get_conn()
                return conn.execute("SELECT COUNT(*) FROM media_items").fetchone()[0]
            finally:
                db.close()

        with ThreadPoolExecutor(max_workers=10) as pool:
            assert list(pool.map(reader, range(10))) == [0] * 10


def test_failed_schema_initialization_closes_connection(tmp_path, monkeypatch):
    from app import config, db

    db.close()
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "broken.sqlite")
    closed = []

    class FakeConnection:
        row_factory = None

        def close(self):
            closed.append(True)

    monkeypatch.setattr(db.sqlite3, "connect", lambda *_a, **_k: FakeConnection())

    def fail_migration(_conn):
        raise RuntimeError("invalid schema")

    monkeypatch.setattr(db, "_migrate", fail_migration)
    with pytest.raises(RuntimeError, match="invalid schema"):
        db.get_conn()
    assert closed == [True]
