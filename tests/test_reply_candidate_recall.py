"""Candidate discovery recall is not reply relevance or an auto-send approval."""
import pytest

from scripts.reply_candidate_recall import audit_candidate_recall


def test_rated_unknown_not_counted_as_negative():
    human = {10: {100: 3, 101: 0, 102: 1}, 20: {201: 2}}
    ranks = {10: (999, 100, 101), 20: (888,)}
    report = audit_candidate_recall(human, ranks, budgets=(1, 2, 3))
    assert report["total_sources"] == 2
    assert report["known_positive_pairs"] == 2
    assert report["oracle_sources_with_positive_in_original_choices"] == 2
    one = report["by_budget"][1]
    assert one["known_positive_found"] == 0
    assert one["ungraded_candidates"] == 2
    assert one["known_negative_found"] == 0
    two = report["by_budget"][2]
    assert two["known_positive_found"] == 1
    assert two["known_negative_found"] == 0
    assert two["ungraded_candidates"] == 2
    assert two["source_coverage_positive"] == 1
    three = report["by_budget"][3]
    assert three["known_positive_found"] == 1
    assert three["known_negative_found"] == 1
    assert three["ungraded_candidates"] == 2


def test_multiple_good_pairs_same_source_count_once_for_source_coverage():
    result = audit_candidate_recall(
        {10: {1: 2, 2: 3}, 20: {3: 0}},
        {10: (2, 1), 20: (3,)}, budgets=(1, 2),
    )
    assert result["known_positive_pairs"] == 2
    assert result["oracle_sources_with_positive_in_original_choices"] == 1
    assert result["by_budget"][1]["known_positive_found"] == 1
    assert result["by_budget"][2]["known_positive_found"] == 2
    assert result["by_budget"][2]["source_coverage_positive"] == 1


def test_empty_ranking_not_falsely_called_quality_failure():
    result = audit_candidate_recall({1: {2: 0, 3: 1}}, {1: ()})
    assert result["known_positive_pairs"] == 0
    assert result["by_budget"][3]["known_positive_recall"] is None
    assert result["by_budget"][3]["ungraded_candidates"] == 0
    assert result["by_budget"][3]["source_coverage_positive"] == 0


@pytest.mark.parametrize("human,ranked,budgets", [
    ({1: {2: 2}}, {1: (2, 2)}, (3,)),
    ({1: {2: 2}}, {1: (True,)}, (3,)),
    ({1: {2: 2}}, {1: (2,), 3: ()}, (3,)),
    ({1: {2: 2}, 3: {2: 1}}, {1: (2,)}, (3,)),
    ({1: {2: 5}}, {1: (2,)}, (3,)),
    ({1: {2: False}}, {1: (2,)}, (3,)),
    ({1: {2: 2}}, {1: (2,)}, (0,)),
    ({1: {2: 2}}, {1: (2,)}, (3, 3)),
])
def test_invalid_evaluation_input_rejected(human, ranked, budgets):
    with pytest.raises(ValueError):
        audit_candidate_recall(human, ranked, budgets=budgets)
