"""Human study inputs must not be invented or silently accepted incomplete."""

from copy import deepcopy

import pytest

from scripts.verify_reply_study_inputs import (
    validate_source_labels,
    validate_tag_reviews,
)


def sources():
    return {
        "stage": "FROZEN_HUMAN_SOURCE_ELICITATION_EMPTY",
        "status": "NOT_GRADED",
        "reviewer": "A",
        "from_frozen_sources_sha256": "sha-sources",
        "sources": [
            {
                "source_id": 7,
                "scenario_ru": "друзья удивились смешной игре",
                "scenario_en": None,
                "desired_reply_ru": "удивлённая реакция",
                "tone": "playful",
                "may_be_sensitive": False,
                "uncertain": False,
            },
            {
                "source_id": 8,
                "scenario_ru": None,
                "scenario_en": None,
                "desired_reply_ru": None,
                "tone": "unclear",
                "may_be_sensitive": "unknown",
                "uncertain": True,
            },
        ],
    }


def tags():
    return {
        "stage": "UNAPPROVED_REPLY_TAG_REVIEW_EMPTY",
        "reviewer": "B",
        "catalog_sha256": "sha-catalog",
        "entries": [
            {"media_id": 12, "review_decision": "approve",
             "suggested_correction": None, "reason": None},
            {"media_id": 13, "review_decision": "quarantine",
             "suggested_correction": None, "reason": "настоящая угроза"},
        ],
    }


def test_valid_complete_source_labels_keep_uncertain_abstentions():
    result = validate_source_labels(
        sources(), expected_ids={7, 8}, sha256="sha-sources", reviewer="A",
    )
    assert result == {"reviewed": 2, "clear": 1, "uncertain": 1}


def test_unfilled_source_packet_is_rejected():
    payload = sources()
    payload["sources"][0]["scenario_ru"] = None
    with pytest.raises(ValueError, match="scenario_ru"):
        validate_source_labels(
            payload, expected_ids={7, 8}, sha256="sha-sources", reviewer="A",
        )


@pytest.mark.parametrize("field,value", [
    ("tone", None), ("tone", "happy"), ("tone", []), ("uncertain", None),
    ("may_be_sensitive", None), ("may_be_sensitive", 1),
])
def test_invalid_required_source_field_fails_closed(field, value):
    payload = sources()
    payload["sources"][0][field] = value
    with pytest.raises(ValueError):
        validate_source_labels(
            payload, expected_ids={7, 8}, sha256="sha-sources", reviewer="A",
        )


def test_uncertainty_must_not_be_disguised_as_playful():
    payload = sources()
    payload["sources"][1]["tone"] = "playful"
    with pytest.raises(ValueError, match="unclear"):
        validate_source_labels(
            payload, expected_ids={7, 8}, sha256="sha-sources", reviewer="A",
        )


@pytest.mark.parametrize("change", [
    lambda p: p["sources"].append(deepcopy(p["sources"][0])),
    lambda p: p["sources"][1].__setitem__("source_id", 99),
    lambda p: p.__setitem__("from_frozen_sources_sha256", "wrong"),
    lambda p: p.__setitem__("reviewer", "B"),
])
def test_source_source_ids_hash_and_reviewer_must_match(change):
    payload = sources()
    change(payload)
    with pytest.raises(ValueError):
        validate_source_labels(
            payload, expected_ids={7, 8}, sha256="sha-sources", reviewer="A",
        )


def test_valid_complete_tag_review_has_no_production_side_effect():
    result = validate_tag_reviews(
        tags(), expected_ids={12, 13}, sha256="sha-catalog", reviewer="B",
    )
    assert result == {"reviewed": 2, "approve": 1, "revise": 0, "quarantine": 1}


def test_unrated_tag_review_is_rejected():
    payload = tags()
    payload["entries"][0]["review_decision"] = None
    with pytest.raises(ValueError, match="review_decision"):
        validate_tag_reviews(
            payload, expected_ids={12, 13}, sha256="sha-catalog", reviewer="B",
        )


def test_tag_revision_needs_explicit_reason_and_correction():
    payload = tags()
    payload["entries"][0]["review_decision"] = "revise"
    with pytest.raises(ValueError, match="suggested_correction"):
        validate_tag_reviews(
            payload, expected_ids={12, 13}, sha256="sha-catalog", reviewer="B",
        )
    payload["entries"][0]["suggested_correction"] = "поправить смысл текста"
    with pytest.raises(ValueError, match="reason"):
        validate_tag_reviews(
            payload, expected_ids={12, 13}, sha256="sha-catalog", reviewer="B",
        )


@pytest.mark.parametrize("change", [
    lambda p: p["entries"].append(deepcopy(p["entries"][0])),
    lambda p: p["entries"][0].__setitem__("media_id", 500),
    lambda p: p.__setitem__("catalog_sha256", "wrong"),
    lambda p: p.__setitem__("reviewer", "A"),
])
def test_tag_ids_hash_and_reviewer_must_match(change):
    payload = tags()
    change(payload)
    with pytest.raises(ValueError):
        validate_tag_reviews(
            payload, expected_ids={12, 13}, sha256="sha-catalog", reviewer="B",
        )


def test_unhashable_tag_decision_is_rejected_cleanly():
    payload = tags()
    payload["entries"][0]["review_decision"] = []
    with pytest.raises(ValueError, match="review_decision"):
        validate_tag_reviews(
            payload, expected_ids={12, 13},
            sha256="sha-catalog", reviewer="B",
        )
