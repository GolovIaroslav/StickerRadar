"""Frozen top-five retrieval pool never includes oracle target automatically."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.freeze_caption_candidates import freeze, select_cases


def test_deterministic_corpus_sampling_without_rank_input():
    visual = [{"id": i, "en": f"scene{i}", "ru": f"сцена{i}"} for i in range(12)]
    gifs = [{"id": i, "en": f"gif{i}", "ru": f"гиф{i}"} for i in range(100, 136)]
    a = select_cases(visual, gifs)
    assert a == select_cases(visual, gifs)
    assert len(a) == 20
    assert len({x["target_id"] for x in a}) == 20
    assert sum(x["family"] == "gif" for x in a) == 8


def test_search_pool_uses_only_baseline_top5_without_oracle():
    cases = [{"family": "visual", "target_id": 99,
              "en": "blue bird", "ru": "синяя птица"}]
    calls = []

    def fake_search(query, *, top_k, media_kind, active_only):
        calls.append((query, top_k, media_kind, active_only))
        assert top_k == 5 and media_kind is None and active_only is True
        ids = [10, 20, 30] if query == "blue bird" else [20, 50, 60]
        return [SimpleNamespace(media_id=i) for i in ids]

    rows, ids = freeze(cases, fake_search, {"visual": {99: [10, 20, 30]}})
    assert ids == [10, 20, 30, 50, 60]
    assert 99 not in ids
    assert len(rows) == 2
    assert all(row["baseline_target_rank"] is None for row in rows)
    assert calls == [("blue bird", 5, None, True),
                     ("синяя птица", 5, None, True)]


def test_baseline_drift_rejected_before_captions():
    cases = [{"family": "gif", "target_id": 3,
              "en": "red", "ru": "красный"}]
    def fn(*a, **kw):
        return [SimpleNamespace(media_id=3)]
    with pytest.raises(ValueError, match="baseline top5 drift"):
        freeze(cases, fn, {"gif": {3: [4]}})


def test_duplicate_search_ids_rejected():
    cases = [{"family": "gif", "target_id": 7,
              "en": "bird", "ru": "птица"}]
    def fn(*a, **kw):
        return [SimpleNamespace(media_id=7), SimpleNamespace(media_id=7)]
    with pytest.raises(ValueError, match="Duplicate IDs"):
        freeze(cases, fn, {"gif": {7: [7, 7]}})
