from __future__ import annotations

import sqlite3
import sys
from types import SimpleNamespace

import pytest

from scripts.eval_curated_search import evaluate_cases, select_current_cases


def test_missing_private_eval_corpus_gives_actionable_error(monkeypatch, tmp_path, capsys):
    from scripts import eval_curated_search

    monkeypatch.setattr(eval_curated_search, "DEFAULT_CORPUS", tmp_path / "private.json")
    monkeypatch.setattr(sys, "argv", ["eval_curated_search.py"])
    with pytest.raises(SystemExit) as failure:
        eval_curated_search.main()
    assert failure.value.code == 2
    assert "Supply --corpus" in capsys.readouterr().err


def test_curated_gif_eval_reports_bilingual_recall():
    cases = [
        {"id": 1, "ru": "белый кот на диване", "en": "white cat on sofa"},
        {"id": 2, "ru": "красное сердце на фоне", "en": "red heart on white"},
    ]
    calls = []

    def fake_search(query, top_k, *, media_kind):
        calls.append((query, top_k, media_kind))
        target = 1 if "cat" in query or "кот" in query else 2
        return [SimpleNamespace(media_id=target, media_kind="gif")]

    report = evaluate_cases(cases, fake_search, media_kind="gif", top_k=10)
    assert report["languages"]["ru"]["counts"]["hit@1"] == 2
    assert report["languages"]["en"]["counts"]["hit@1"] == 2
    assert all(kind == "gif" for _query, _k, kind in calls)
    assert len(calls) == 4


def test_curated_gif_eval_rejects_bad_corpus_or_kind_leakage():
    case = {"id": 3, "ru": "некоторый тестовый запрос", "en": "example test query"}

    def wrong_kind(*_args, **_kwargs):
        return [SimpleNamespace(media_id=3, media_kind="sticker")]

    with pytest.raises(AssertionError, match="wrong media"):
        evaluate_cases([case], wrong_kind, media_kind="gif")
    with pytest.raises(ValueError, match="distinct"):
        evaluate_cases([case, case], wrong_kind)


def test_current_gif_eval_keeps_only_saved_gifs():
    cases = [
        {"id": 1, "ru": "кот на столе", "en": "cat on desk"},
        {"id": 2, "ru": "красная машина", "en": "red car"},
        {"id": 3, "ru": "жёлтая птица", "en": "yellow bird"},
    ]
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE media_items(id INTEGER PRIMARY KEY,media_kind TEXT,"
        "is_saved_gif INTEGER,is_installed INTEGER,is_favorite INTEGER,is_recent INTEGER)"
    )
    conn.executemany(
        "INSERT INTO media_items VALUES(?,?,?,?,?,?)",
        [(1, "gif", 1, 0, 0, 0), (2, "gif", 0, 0, 0, 0),
         (3, "sticker", 0, 1, 0, 0)],
    )
    try:
        assert [c["id"] for c in select_current_cases(cases, conn, "gif")] == [1]
        assert [c["id"] for c in select_current_cases(cases, conn, None)] == [1, 3]
    finally:
        conn.close()


def test_current_eval_passes_active_filter_to_search():
    cases = [{"id": 1, "ru": "белый кот сидит", "en": "white cat sitting"}]
    calls = []

    def fake_search(query, top_k, *, media_kind, active_only):
        calls.append((media_kind, active_only))
        return [SimpleNamespace(media_id=1, media_kind="gif")]

    result = evaluate_cases(cases, fake_search, media_kind="gif", active_only=True)
    assert result["active_only"] is True
    assert calls == [("gif", True), ("gif", True)]
