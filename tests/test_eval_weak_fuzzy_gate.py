"""Weak OCR confidence branch must be isolated, leave original code unmodified."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.eval_weak_fuzzy_gate import evaluate_cases, shadow_variant, summary


def fake_search(query, *, top_k=50, media_kind=None, active_only=True):
    ocr_lexical = {"a": 0.225} if query == "weak" else {"a": 0.90}
    if ocr_lexical:
        rank = (11, 22, 33)
    else:
        rank = (22, 11, 33)
    return [SimpleNamespace(media_id=id) for id in rank[:top_k]]


def test_one_changed_fuzzy_condition_not_model_or_ocr_match():
    namespace = SimpleNamespace(search=fake_search)
    base = shadow_variant(namespace, weak_fuzzy_gate=False)
    guarded = shadow_variant(namespace, weak_fuzzy_gate=True)
    assert [x.media_id for x in base("weak")] == [11, 22, 33]
    assert [x.media_id for x in guarded("weak")] == [22, 11, 33]
    assert [x.media_id for x in guarded("strong")] == [11, 22, 33]
    assert [x.media_id for x in fake_search("weak")] == [11, 22, 33]


def test_ranks_and_baseline_drift_explicit():
    n = SimpleNamespace(search=fake_search)
    cases = [
        {"query": "weak", "family": "text", "lang": "en",
         "target_id": 22, "top50": [11, 22, 33]},
    ]
    rows, drifts = evaluate_cases(
        cases, shadow_variant(n, weak_fuzzy_gate=False),
        shadow_variant(n, weak_fuzzy_gate=True),
    )
    assert not drifts
    assert rows[0]["original_rank"] == 2
    assert rows[0]["gated_rank"] == 1
    assert rows[0]["changed_top10"]
    assert summary(rows, "original")["hits"]["@1"] == 0
    assert summary(rows, "gated")["hits"]["@1"] == 1
    bad = [{**cases[0], "top50": [999]}]
    _, drifts = evaluate_cases(
        bad, shadow_variant(n, weak_fuzzy_gate=False),
        shadow_variant(n, weak_fuzzy_gate=True),
    )
    assert len(drifts) == 1


def test_source_contract_rejects_incompatible_rewrite():
    n = SimpleNamespace(search=lambda q: [])
    with pytest.raises(ValueError, match="source contract"):
        shadow_variant(n, weak_fuzzy_gate=True)
