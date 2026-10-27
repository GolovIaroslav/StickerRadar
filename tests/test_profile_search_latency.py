"""Timing study must be rank preserving, sample fixed strata, and clean up patches."""
from types import SimpleNamespace

import pytest

from scripts.profile_search_latency import profile_one, run, sample_cases


def rows():
    return [
        {
            "family": family, "lang": lang, "query": f"{family}_{lang}_{n}",
            "top50": [1, 2, 3],
        }
        for family in ("text", "visual", "gif")
        for lang in ("en", "ru")
        for n in range(3)
    ]


def test_deterministic_balanced_case_selection():
    chosen = sample_cases(rows(), per_stratum=2)
    assert len(chosen) == 12
    assert len({x["query"] for x in chosen}) == 12
    assert chosen == sample_cases(rows(), per_stratum=2)
    with pytest.raises(ValueError, match="six"):
        sample_cases(rows()[:2], per_stratum=1)
    with pytest.raises(ValueError, match="positive"):
        sample_cases(rows(), per_stratum=0)


def test_instrumentation_restores_original_methods():
    class TestStage:
        calls = 0

        def match(self):
            TestStage.calls += 1

    def fake_search(query, *, top_k, media_kind, active_only):
        assert query == "sample" and top_k == 50
        assert media_kind is None and active_only
        TestStage().match()
        return [SimpleNamespace(media_id=i) for i in (1, 2, 3)]

    before = TestStage.match
    ids, total, timings, counts = profile_one(
        fake_search, "sample", stage_map={"fuzzy": (TestStage, "match")}
    )
    assert ids == [1, 2, 3]
    assert counts == {"fuzzy": 1}
    assert timings["fuzzy"] >= 0
    assert total >= timings["fuzzy"]
    assert TestStage.match is before


def test_latency_report_checks_top50_frozen_and_stays_pure():
    def fake_search(query, *, top_k, media_kind, active_only):
        return [SimpleNamespace(media_id=i) for i in (1, 2, 3)]

    selected = rows()[:3]
    report = run(selected, fake_search, {})
    assert len(report["queries"]) == 3
    assert report["summary"]["full_top50_rank_drifts"] == 0
    assert report["summary"]["stage_median_ms"] == {}
    assert all(row["top50_equal_baseline"] for row in report["queries"])
    assert selected == rows()[:3]

    selected[2]["top50"] = [2, 1, 3]
    with pytest.raises(ValueError, match="rank drift"):
        run(selected, fake_search, {})
