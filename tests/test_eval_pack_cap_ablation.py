"""Cap-only shadow source replacement and preserved per-query model encodings."""
from __future__ import annotations

from types import SimpleNamespace

from scripts.eval_pack_cap_ablation import (
    MemoEmbedder,
    run_queries,
    shadow_search,
)


def fake_search(query, top_k=50, *, media_kind=None, active_only=True):
    set_count = {}
    results = []
    for mid, key in ((1, "A"), (2, "A"), (3, "A"), (4, "A"), (5, "B")):
        if set_count.get(key, 0) >= 3:
            continue
        set_count[key] = set_count.get(key, 0) + 1
        results.append(SimpleNamespace(media_id=mid, set_short_name=key))
    return results[:top_k]


def test_compiled_cap_change_and_original_unmodified():
    original = SimpleNamespace(search=fake_search)
    three = shadow_search(original, 3)
    six = shadow_search(original, 6)
    assert [r.media_id for r in fake_search("hello")] == [1, 2, 3, 5]
    assert [r.media_id for r in three("hello")] == [1, 2, 3, 5]
    assert [r.media_id for r in six("hello")] == [1, 2, 3, 4, 5]


def test_encoding_memo_does_not_alter_model_call_contract():
    class Fake:
        model_name = "mock/image"
        def __init__(self):
            self.calls = []
        def model_id(self):
            return "mock/text"
        def embed_text(self, query, *, is_query=False):
            self.calls.append((query, is_query))
            return (query, is_query)
    mock = Fake()
    wrapped = MemoEmbedder(mock)
    assert wrapped.model_name == "mock/image"
    assert wrapped.model_id() == "mock/text"
    assert wrapped.embed_text("hello", is_query=True) == ("hello", True)
    assert wrapped.embed_text("hello", is_query=True) == ("hello", True)
    assert wrapped.embed_text("hello", is_query=False) == ("hello", False)
    assert mock.calls == [("hello", True), ("hello", False)]


def test_rank_and_pack_diversity_with_cap6():
    variants = {3: shadow_search(SimpleNamespace(search=fake_search), 3),
                6: shadow_search(SimpleNamespace(search=fake_search), 6)}
    cases = [{
        "family": "visual", "lang": "en", "target_id": 4,
        "query": "query", "top50": [1, 2, 3, 5],
    }]
    results, drifts = run_queries(cases, variants)
    assert not drifts
    assert results[0]["by_cap"]["3"]["rank"] is None
    assert results[0]["by_cap"]["6"]["rank"] == 4
    assert results[0]["by_cap"]["3"]["unique_packs_top10"] == 2
    assert results[0]["by_cap"]["6"]["highest_pack_count_top10"] == 4


def test_invalid_source_rejected():
    from pytest import raises

    with raises(ValueError, match="source contract"):
        shadow_search(SimpleNamespace(search=lambda q: []), 6)
    with raises(ValueError, match="Pack cap"):
        shadow_search(SimpleNamespace(search=fake_search), 0)
