from __future__ import annotations

import fcntl
import os


def test_bot_sync_detects_worker_file_lock(monkeypatch, tmp_path):
    from app import bot, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    path = tmp_path / "model-backfill.lock"
    worker_fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(worker_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert bot._acquire_sync_disk_lock() is None
    finally:
        os.close(worker_fd)

    sync_fd = bot._acquire_sync_disk_lock()
    assert sync_fd is not None and sync_fd >= 0
    os.close(sync_fd)
