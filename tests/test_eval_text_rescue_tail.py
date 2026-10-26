"""A tail rescue must preserve the original first page and pack diversity."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.eval_text_rescue_tail import compare, eligible, rescue_tail


def hit(mid: int, pack: str | None = None):
    return SimpleNamespace(media_id=mid, set_short_name=pack)


def test_first_ten_immutable_even_with_text_matches():
    old = [hit(i, f"pack{i//3}") for i in range(1, 51)]
    added = [hit(400+i, f"extra{i//3}") for i in range(1, 31)]
    appended = rescue_tail(old, added)
    assert [x.media_id for x in appended[:10]] == list(range(1, 11))
    assert 401 in [x.media_id for x in appended[10:]]
    assert len(appended) <= 50
    assert len({x.media_id for x in appended}) == len(appended)


def test_pack_cap_still_applies_to_extra_tail():
    original = [hit(i, "same" if i <= 3 else f"other{i}") for i in range(1, 11)]
    text = [hit(999, "same"), hit(888, "new"), hit(887, "new")]
    result = rescue_tail(original, text, top_k=14, text_quota=3)
    ids = [x.media_id for x in result]
    assert ids[:10] == list(range(1, 11))
    assert 999 not in ids
    assert 888 in ids and 887 in ids


def test_intent_route_protects_gif_first_and_all_russian():
    case = {
        "query": "stop swearing and talk politely", "lang": "en",
        "top50": [1, 2, 3], "family": "text",
    }
    margins = {case["query"]: .08}
    kinds = {1: "sticker", 2: "gif"}
    assert eligible(case, margins, kinds)
    assert not eligible({**case, "lang": "ru"}, margins, kinds)
    assert not eligible({**case, "top50": [2, 1, 3]}, margins, kinds)
    assert not eligible(case, {case["query"]: .01}, kinds)


def test_comparison_does_not_add_correct_target_as_oracle():
    case = {
        "query": "stop swearing", "lang": "en", "family": "text",
        "target_id": 999, "rank": None, "top50": [1, 2, 3],
    }
    called = []
    def text_search(query, *, top_k, media_kind, active_only):
        called.append(query)
        return [hit(4, "different"), hit(5, "extra")]
    rows = compare(
        [case], {case["query"]: .07},
        {1: "sticker", 2: "sticker", 3: "gif"},
        {1: "a", 2: "b", 3: "c"},
        text_search,
    )
    assert called == ["stop swearing"]
    assert all(v["rank"] is None for v in rows[0]["modes"].values())
    assert rows[0]["modes"]["tail_10_30"]["top10"] == [1, 2, 3]
    assert all(999 not in v["top10"] for v in rows[0]["modes"].values())
    assert rows[0]["text_only_seconds"] >= 0
    assert rows[0]["modes"]["tail_10_30"]["top50"] == [1, 2, 3]
    assert rows[0]["modes"]["tail_10_30"]["overlap_baseline_top50"] == 3
    assert rows[0]["modes"]["tail_10_30"]["unique_packs_top30"] == 3


def test_tail_input_validation():
    with pytest.raises(ValueError, match="Duplicate"):
        rescue_tail([hit(1), hit(1)], [hit(2)])
    with pytest.raises(ValueError, match="Invalid"):
        rescue_tail([hit(1)], [hit(2)], fixed_first=0)
