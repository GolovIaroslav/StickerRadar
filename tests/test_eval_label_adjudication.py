"""Single-label verdict needs two actual, unmodified relevance grades."""
from __future__ import annotations

import pytest

from scripts.eval_label_adjudication import adjudicate, parse_grade


def sample():
    mapping = {
        "study": "single-label-relevance-adjudication-v1",
        "target_id_private": 681,
        "original_en_query": "I feel terrible and need cheering up",
        "code": "M-001-0123456789ab",
    }
    forms = []
    for reviewer in ("A", "B"):
        forms.append({
            "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
            "reviewer": reviewer,
            "grading_scale": [0, 1, 2, 3],
            "queries": [{
                "query_code": "Q-001",
                "query": mapping["original_en_query"],
                "items": [{
                    "media_code": mapping["code"],
                    "image": "images/M-001-0123456789ab.png",
                    "grade": None,
                }],
            }],
        })
    return mapping, forms


def test_unrated_packet_fails_closed():
    mapping, forms = sample()
    with pytest.raises(ValueError, match="blank"):
        adjudicate(mapping, *forms)
    forms[0]["queries"][0]["items"][0]["grade"] = True
    with pytest.raises(ValueError, match="blank or invalid"):
        parse_grade(mapping, forms[0], "A")


@pytest.mark.parametrize("grades,verdict", [
    ((3, 2), "BOTH_REVIEWERS_FIND_RELEVANT"),
    ((0, 1), "BOTH_REVIEWERS_FIND_WEAK_OR_UNSUITABLE"),
    ((1, 3), "REVIEWERS_DISAGREE_ON_RELEVANCE"),
])
def test_no_inferred_labels_and_separate_reviewers(grades, verdict):
    mapping, forms = sample()
    for form, grade in zip(forms, grades, strict=True):
        form["queries"][0]["items"][0]["grade"] = grade
    report = adjudicate(mapping, *forms)
    assert report["verdict"] == verdict
    assert report["grades"] == {"A": grades[0], "B": grades[1]}
    assert report["target_id_private"] == 681
    assert "accuracy" not in report
    assert "SUBMITTED_HUMAN_ORIGIN_NOT_VERIFIED" == report["status"]


def test_immutable_query_and_image_code():
    mapping, forms = sample()
    for form in forms:
        form["queries"][0]["items"][0]["grade"] = 1
    forms[1]["queries"][0]["query"] = "modified query"
    with pytest.raises(ValueError, match="English query changed"):
        adjudicate(mapping, *forms)
    forms[1]["queries"][0]["query"] = mapping["original_en_query"]
    forms[1]["queries"][0]["items"][0]["media_code"] = "M-001-wrong"
    with pytest.raises(ValueError, match="media code changed"):
        adjudicate(mapping, *forms)
