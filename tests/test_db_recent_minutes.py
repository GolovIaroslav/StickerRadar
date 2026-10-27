from __future__ import annotations

import sqlite3


def test_short_cooldown_does_not_confuse_hour_old_history(monkeypatch):
    from app import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE sent_media_history (
            chat_id TEXT, media_id INTEGER, sent_at TEXT
        );
        INSERT INTO sent_media_history VALUES ('77', 1, datetime('now', '-4 hours'));
        INSERT INTO sent_media_history VALUES ('77', 2, datetime('now', '-5 minutes'));
    """)
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    assert db.recent_sent_media_minutes(77, minutes=15) == {2}
    assert db.recent_sent_media_minutes(78, minutes=15) == set()
    conn.close()
