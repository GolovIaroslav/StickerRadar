"""Visual-first intent shadow keeps literal original and avoids target-ID routing."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from scripts.eval_visual_first_intent_guard import (
    classify_query_text,
    route,
    run_cases,
    visual_guard_shadow,
)


def fake_search(query):
    text_best = {"text": 0.44}
    if query == "ask for text":
        text_best = {"text": 0.44}
    sticker_visual_first = (
        bool(text_best)
        and max(text_best.values()) < 0.55
    )
    return sticker_visual_first


def test_guard_modifies_only_image_override_not_function_body():
    source = SimpleNamespace(search=fake_search)
    original = fake_search("ask for text")
    shadow = visual_guard_shadow(source)
    shadow.__globals__["_shadow_text_intent"] = lambda query: query == "ask for text"
    assert original is True
    assert shadow("ask for text") is False
    assert shadow("other") is True
    assert fake_search("ask for text") is True


def test_text_intent_uses_only_query_words_not_media_target():
    inputs = [
        {"query": "stop swearing and talk politely", "lang": "en", "id": 871},
        {"query": "white cat with red hat", "lang": "en", "id": 1234},
        {"query": "stop swearing and talk politely", "lang": "en", "id": 9999},
    ]
    seen = []

    def embed(texts, *, is_query):
        assert is_query is False
        seen.extend(texts)
        vectors = []
        for x in texts:
            v = np.zeros(1024, dtype=np.float32)
            v[0 if ("stop swearing" in x or "message" in x or "say to another" in x) else 1] = 1
            vectors.append(v)
        return vectors

    margins = classify_query_text(inputs, embed)
    assert "stop swearing and talk politely" in margins
    assert len(margins) == 2
    assert "871" not in " ".join(seen)
    assert route({"first": .10, "second": .02}, "first") is True
    assert route({"first": .10, "second": .02}, "second") is False
    assert route({"first": .03}, "first") is False
    assert route({"first": .2}, "не ругайся матом") is False


def test_rank_eval_uses_frozen_baseline_and_flags_drift():
    cases = [
        {"query": "talk politely", "family": "text", "lang": "en",
         "target_id": 3, "rank": 3, "top50": [1, 2, 3]},
    ]
    def baseline(query, top_k, *, media_kind, active_only):
        return [SimpleNamespace(media_id=x) for x in (1, 2, 3)]
    def gated(query, top_k, *, media_kind, active_only):
        return [SimpleNamespace(media_id=x) for x in (3, 1, 2)]
    rows, drifts = run_cases(cases, gated, baseline_fn=baseline)
    assert not drifts
    assert rows[0]["baseline_rank"] == 3
    assert rows[0]["gated_rank"] == 1
    assert rows[0]["changed_top10"]
    wrong = [{**cases[0], "top50": [2, 1, 3]}]
    _, drifts = run_cases(wrong, gated, baseline_fn=baseline)
    assert len(drifts) == 1
