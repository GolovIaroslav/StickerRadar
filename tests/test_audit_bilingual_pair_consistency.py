"""The paired-language audit is descriptive and fails on inconsistent ranks."""
from copy import deepcopy

import pytest

from scripts.audit_bilingual_pair_consistency import pair_queries, summarize


def corpus():
    base = list(range(1, 51))
    rows = []
    for family, target in (("text", 101), ("visual", 102), ("gif", 103)):
        for lang in ("ru", "en"):
            results = base.copy()
            if (family, lang) in (("text", "ru"), ("visual", "en")):
                results = [target] + base[:49]
            rank = 1 if target in results else None
            rows.append({
                "family": family, "target_id": target, "lang": lang,
                "rank": rank, "query": f"{family} question in {lang}",
                "top50": results,
            })
    return {"study": "mixed-depth-recall-v1", "queries": rows}


def test_pairing_requires_exact_identity_but_not_literal_translations():
    data = corpus()
    rows = pair_queries(data, expected_pairs=3)
    assert len(rows) == 3
    by_family = {row["family"]: row for row in rows}
    assert by_family["text"]["rank"] == {"ru": 1, "en": None}
    assert by_family["visual"]["rank"] == {"ru": None, "en": 1}
    assert by_family["gif"]["rank"] == {"ru": None, "en": None}
    assert by_family["text"]["shared_top"]["10"] == 9
    summary = summarize(rows)
    assert summary["all"]["pairs"] == 3
    assert summary["text"]["rank_preference"] == {
        "ru_better": 1, "en_better": 0, "equal": 0
    }
    assert summary["visual"]["en"]["target_hit_at"]["10"] == 1


@pytest.mark.parametrize("error", [
    "missing_pair", "duplicate_lang", "rank_mismatch", "invalid_list",
    "duplicate_hit", "unknown_lang", "wrong_type", "wrong_study",
])
def test_rejects_corrupted_bilingual_baseline(error):
    data = deepcopy(corpus())
    if error == "missing_pair":
        data["queries"].pop()
    if error == "duplicate_lang":
        data["queries"][0] = deepcopy(data["queries"][1])
    if error == "rank_mismatch":
        data["queries"][0]["rank"] = 4
    if error == "invalid_list":
        data["queries"][0]["top50"].pop()
    if error == "duplicate_hit":
        data["queries"][0]["top50"][0] = data["queries"][0]["top50"][1]
    if error == "unknown_lang":
        data["queries"][0]["lang"] = "sk"
    if error == "wrong_type":
        data["queries"][0]["target_id"] = True
    if error == "wrong_study":
        data["study"] = "made-up"
    with pytest.raises(ValueError):
        pair_queries(data, expected_pairs=3)


def test_no_empty_family_reporting():
    rows = pair_queries(corpus(), expected_pairs=3)
    with pytest.raises(ValueError, match="Empty bilingual"):
        summarize(rows[:2])
