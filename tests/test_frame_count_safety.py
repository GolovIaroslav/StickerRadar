from __future__ import annotations

import pytest


def test_frame_count_change_requires_explicit_reindex(monkeypatch):
    from app import scanner

    monkeypatch.setattr(scanner.config, "FRAME_COUNT", 5)
    monkeypatch.setattr(scanner.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scanner.config, "require_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(scanner.db, "get_conn", lambda: None)
    monkeypatch.setattr(scanner.db, "get_app_state", lambda _key: "3")
    monkeypatch.setattr(
        scanner.db, "force_reindex",
        lambda: pytest.fail("unexpected destructive reindex"),
    )
    with pytest.raises(RuntimeError, match="sync --reindex"):
        scanner._run_preview(None)
