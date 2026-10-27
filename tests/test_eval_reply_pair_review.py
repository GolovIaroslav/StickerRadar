from __future__ import annotations

import pytest

from scripts.eval_reply_pair_review import compare


def fixture():
    key = {"pairs": [
        {"media_code": "M-001", "source_id": 101, "reply_id": 1,
         "source_kind": "known_sad", "baseline_rank": 1, "contrastive_rank": 3},
        {"media_code": "M-002", "source_id": 101, "reply_id": 2,
         "source_kind": "known_sad", "baseline_rank": 3, "contrastive_rank": 1},
        {"media_code": "M-003", "source_id": 103, "reply_id": 3,
         "source_kind": "unseen", "baseline_rank": 1, "contrastive_rank": 2},
        {"media_code": "M-004", "source_id": 103, "reply_id": 4,
         "source_kind": "unseen", "baseline_rank": 2, "contrastive_rank": 1},
    ]}
    review = {
        "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
        "reviewer": "A",
        "queries": [{"items": [
            {"media_code": "M-001", "grade": 3},
            {"media_code": "M-002", "grade": 1},
            {"media_code": "M-003", "grade": 0},
            {"media_code": "M-004", "grade": 2},
        ]}],
    }
    return key, review


def test_reviewer_comparison_counts_paired_wins_without_fake_scores():
    key, review = fixture()
    result = compare(key, review)
    assert result["graded_pairs"] == 4
    assert result["complete_sources"] == 2
    assert result["baseline_wins"] == 1
    assert result["shadow_wins"] == 1
    assert result["by_category"]["unseen"]["shadow_wins"] == 1
    assert result["by_category"]["known"]["baseline_wins"] == 1
    review["queries"][0]["items"][3]["grade"] = None
    partial = compare(key, review)
    assert partial["graded_pairs"] == 3
    assert partial["complete_sources"] == 1
    assert partial["missing_sources"] == 1
    assert partial["shadow_wins"] == 0


def test_reviewer_comparison_rejects_invalid_or_mismatched_grades():
    key, review = fixture()
    review["queries"][0]["items"][2]["grade"] = 5
    with pytest.raises(ValueError, match="grade"):
        compare(key, review)
    review["queries"][0]["items"][2]["grade"] = None
    review["queries"][0]["items"].pop()
    with pytest.raises(ValueError, match="missing"):
        compare(key, review)



def test_identical_top_one_is_not_counted_as_competitive_tie():
    key = {"pairs": [
        {
            "media_code": "M-A", "source_id": 537, "reply_id": 681,
            "source_kind": "known_sad",
            "baseline_rank": 1, "contrastive_rank": 1,
        },
        {
            "media_code": "M-B", "source_id": 537, "reply_id": 387,
            "source_kind": "known_sad",
            "baseline_rank": 2, "contrastive_rank": 2,
        },
    ]}
    review = {
        "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
        "reviewer": "A",
        "queries": [{"items": [
            {"media_code": "M-A", "grade": 3},
            {"media_code": "M-B", "grade": 1},
        ]}],
    }
    result = compare(key, review)
    assert result["complete_sources"] == 1
    assert result["identical_top1"] == 1
    assert result["compared_sources"] == 0
    assert result["ties"] == 0
    assert result["by_category"]["known"]["identical_top1"] == 1
    assert result["pairs"][0]["winner"] == "identical_top1"


def test_distinct_recommendations_with_equal_human_grades_are_tie():
    key, review = fixture()
    review["queries"][0]["items"][1]["grade"] = 3
    review["queries"][0]["items"][3]["grade"] = 0
    result = compare(key, review)
    assert result["identical_top1"] == 0
    assert result["compared_sources"] == 2
    assert result["ties"] == 2
