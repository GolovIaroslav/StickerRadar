"""Depth evaluation: no target injection, deterministic coverage and drift detection."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.eval_mixed_recall_depth import audit, build_cases, find_rank, score


def example_manifest():
    # The real manifest has exactly 40 frozen query rows; vary identifiers only.
    queries = []
    for mid in range(1, 21):
        for lang in ("en", "ru"):
            queries.append({
                "family": "visual" if mid <= 12 else "gif",
                "lang": lang, "target_id": mid, "query": f"query{mid}{lang}",
                "baseline_ids": [1000 + mid, 2000 + mid],
            })
    return {"study": "frozen-mixed-top5-caption-rerank-v1", "queries": queries}


def test_build_cases_excludes_only_inactive_text_without_oracle():
    text = [
        {"id": 101, "en": "dog", "ru": "собака"},
        {"id": 102, "en": "cat", "ru": "кошка"},
    ]
    cases, excluded = build_cases(example_manifest(), text, set(range(1, 21)) | {101})
    assert len(cases) == 42
    assert excluded == [102]
    assert cases[-2]["expected_top5"] is None
    assert cases[-1]["query"] == "собака"
    assert cases[-2]["target_id"] == 101


def test_frozen_query_cannot_become_inactive_without_detection():
    with pytest.raises(ValueError, match="became inactive"):
        build_cases(example_manifest(), [], set(range(1, 20)))


def test_depth_metrics_and_incorrect_rank_not_inserted():
    rows = [
        {"target_id": 1, "query": "q1", "family": "text", "lang": "en", "rank": 1},
        {"target_id": 2, "query": "q2", "family": "text", "lang": "en", "rank": 30},
        {"target_id": 3, "query": "q3", "family": "text", "lang": "en", "rank": 50},
        {"target_id": 4, "query": "q4", "family": "text", "lang": "en", "rank": None},
    ]
    m = score(rows)
    assert m["hits"] == {"@1": 1, "@5": 1, "@10": 1, "@30": 2, "@50": 3}
    assert m["mrr@50"] == round((1 + 1 / 30 + 1 / 50) / 4, 6)
    assert m["missed@50"] == [{
        "target_id": 4, "query": "q4", "family": "text", "lang": "en",
    }]
    assert find_rank([10, 20, 30], 99) is None


def test_audit_reports_frozen_topfive_drift_and_keeps_actual_order():
    cases = [{
        "family": "visual", "lang": "en", "target_id": 77,
        "query": "jumping rabbit", "expected_top5": [22, 77],
    }]
    def search_fn(query, *, top_k, media_kind, active_only):
        assert top_k == 50 and media_kind is None and active_only is True
        return [SimpleNamespace(media_id=x) for x in (77, 22, 30)]
    rows, drifts = audit(cases, search_fn, saved_text_en={})
    assert rows[0]["rank"] == 1
    assert rows[0]["top50"] == [77, 22, 30]
    assert rows[0]["latency_seconds"] >= 0
    assert len(drifts) == 1
    assert drifts[0]["expected"] == [22, 77]


def test_saved_text_en_reference_is_checked():
    cases = [{
        "family": "text", "lang": "en", "target_id": 101,
        "query": "apple", "expected_top5": None,
    }]
    def search_fn(*a, **kw):
        return [SimpleNamespace(media_id=101), SimpleNamespace(media_id=90)]
    _, drifts = audit(cases, search_fn, saved_text_en={101: [90, 101]})
    assert len(drifts) == 1
