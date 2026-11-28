"""Evaluate *known* candidate recall without inventing labels for ungraded pairs.

Offline development only. An ungraded retrieved candidate is UNKNOWN, not
negative or positive; no metric here can authorize production sticker sends.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence


def audit_candidate_recall(
    grades: Mapping[int, Mapping[int, int]],
    ranked: Mapping[int, Sequence[int]],
    *,
    budgets: tuple[int, ...] = (3, 10, 20),
) -> dict:
    """Measure exposure of previously rated replies in candidate longlists."""
    if (
        not isinstance(budgets, tuple) or not budgets
        or any(type(k) is not int or k < 1 for k in budgets)
        or list(budgets) != sorted(set(budgets))
    ):
        raise ValueError("budgets must be distinct, ascending, positive integers")
    if not isinstance(grades, Mapping) or not isinstance(ranked, Mapping):
        raise ValueError("expected source-id mappings")
    if set(grades) != set(ranked):
        raise ValueError("source IDs must match exactly")

    total_positive = 0
    oracle_sources = 0
    for sid, rated in grades.items():
        if type(sid) is not int or sid < 1 or not isinstance(rated, Mapping):
            raise ValueError("invalid source or rating map")
        choices = ranked[sid]
        if not isinstance(choices, (tuple, list)) or any(
            type(mid) is not int or mid < 1 for mid in choices
        ):
            raise ValueError("invalid candidate list")
        if len(choices) != len(set(choices)):
            raise ValueError("duplicate candidate in one source list")
        for mid, grade in rated.items():
            if type(mid) is not int or mid < 1 or type(grade) is not int or not 0 <= grade <= 3:
                raise ValueError("invalid media grade")
        positives = sum(g >= 2 for g in rated.values())
        total_positive += positives
        oracle_sources += positives > 0

    by_budget = {}
    for limit in budgets:
        positive_found = negative_found = ungraded = proposed = 0
        covered = sources_with_any = 0
        for sid, rated in grades.items():
            ids = ranked[sid][:limit]
            proposed += len(ids)
            sources_with_any += bool(ids)
            source_positive = False
            for mid in ids:
                grade = rated.get(mid)
                if grade is None:
                    ungraded += 1
                elif grade >= 2:
                    positive_found += 1
                    source_positive = True
                else:
                    negative_found += 1
            covered += source_positive
        by_budget[limit] = {
            "known_positive_found": positive_found,
            "known_positive_recall": (
                round(positive_found / total_positive, 4) if total_positive else None
            ),
            "source_coverage_positive": covered,
            "source_count_with_any_candidates": sources_with_any,
            "proposed_candidates": proposed,
            "known_negative_found": negative_found,
            "ungraded_candidates": ungraded,
        }
    return {
        "total_sources": len(grades),
        "known_positive_pairs": total_positive,
        "oracle_sources_with_positive_in_original_choices": oracle_sources,
        "by_budget": by_budget,
        "independent_relevance_validated": False,
        "not_for_auto_send": True,
    }
