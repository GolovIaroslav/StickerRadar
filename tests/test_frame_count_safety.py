from __future__ import annotations

from types import SimpleNamespace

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


def test_explicit_reindex_updates_frame_count_state(monkeypatch):
    from app import __main__ as main
    from app import config, db, scanner

    monkeypatch.setattr(main, "_apply_profile", lambda _args: None)
    monkeypatch.setattr(config, "FRAME_COUNT", 5)
    monkeypatch.setattr(config, "require_login_config", lambda: None)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(db, "get_conn", lambda: None)
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr(db, "force_reindex", lambda: 7)
    states = []
    monkeypatch.setattr(db, "set_app_state", lambda key, value: states.append((key, value)))
    monkeypatch.setattr(scanner, "_run_preview", lambda _limit: None)

    main.cmd_sync(SimpleNamespace(
        reindex=True, reocr=False, preview=True, metadata=False,
        download=False, ocr=False, embed=False, ocr_text_embed=False,
        text_embed_backfill=False, frames=None, keep_previews=False,
        limit=0, profile=None,
    ))
    assert states == [("frame_count", "5")]
