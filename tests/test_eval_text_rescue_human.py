"""Blind reviews fail closed and only provide paired conditional top30 metrics."""
from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.eval_text_rescue_human import aggregate, parse_reviewer, quality
from scripts.prepare_text_rescue_review import blank_review, freeze_changed
from tests.test_prepare_text_rescue_review import frozen_fixture


def fixtures():
    source, baseline = frozen_fixture()
    frozen, ids = freeze_changed(source, baseline)
    codes = {mid: f"M-{mid}" for mid in ids}
    mapping = {
        "study": "text-rescue-human-top30-v1",
        "cutoff": 30, "changed_queries": frozen,
        "media": {
            str(mid): {"blind_code": codes[mid]} for mid in ids
        },
    }
    forms = []
    for reviewer, seed in (("A", 7), ("B", 8)):
        forms.append({
            "stage": "INDEPENDENT_HUMAN_GRADES_EMPTY",
            "reviewer": reviewer, "cutoff": 30,
            "queries": [blank_review(q, codes, seed) for q in frozen],
        })
    return source, baseline, mapping, forms


def test_grade_scoring_improves_precision_and_ndcg_for_new_match():
    _, _, mapping, _ = fixtures()
    case = mapping["changed_queries"][0]
    grades = {mid: 0 for mid in case["pool_ids_private"]}
    grades[999] = 3
    improvement = quality(case, grades)
    assert improvement["delta_precision30"] == round(1 / 30, 7)
    assert improvement["delta_pooled_ndcg30"] > 0
    assert improvement["pooled_recall30_original"] == 0
    assert improvement["pooled_recall30_rescue"] == 1
    # Remove the injected candidate's relevance, keep the displaced old #30.
    grades[999] = 0
    grades[30] = 3
    harm = quality(case, grades)
    assert harm["delta_precision30"] < 0
    assert harm["delta_pooled_ndcg30"] < 0
    all_zero = quality(case, {mid: 0 for mid in grades})
    assert all_zero["delta_pooled_ndcg30"] == 0
    assert all_zero["pooled_ndcg30_original"] is None
    assert all_zero["pooled_recall30_rescue"] is None


def test_review_forms_cannot_invent_grades_or_change_mapping():
    source, baseline, mapping, forms = fixtures()
    case = mapping["changed_queries"][0]
    with pytest.raises(ValueError, match="Blank or invalid"):
        aggregate(source, baseline, mapping, *forms)
    fake = deepcopy(forms[0])
    for item in fake["queries"][0]["items"]:
        item["grade"] = 0
    fake["queries"][0]["items"][0]["grade"] = True
    with pytest.raises(ValueError, match="Blank or invalid"):
        parse_reviewer(fake, "A", [case], mapping["media"])
    fake["queries"][0]["items"][0]["grade"] = 0
    fake["queries"][0]["items"][0]["image"] = "images/incorrect.png"
    with pytest.raises(ValueError, match="image identity"):
        parse_reviewer(fake, "A", [case], mapping["media"])
    fake["queries"][0]["items"][0]["image"] = (
        f"images/{fake['queries'][0]['items'][0]['media_code']}.png"
    )
    fake["queries"][0]["items"][1]["media_code"] = fake["queries"][0]["items"][0]["media_code"]
    with pytest.raises(ValueError, match="duplicated"):
        parse_reviewer(fake, "A", [case], mapping["media"])


def test_reviewer_scores_are_separate_and_unchanged_queries_zero_contribution():
    source, baseline, mapping, forms = fixtures()
    for item in forms[0]["queries"][0]["items"]:
        item["grade"] = 3 if item["media_code"] == "M-999" else 0
    for item in forms[1]["queries"][0]["items"]:
        item["grade"] = 3 if item["media_code"] == "M-30" else 0
    result = aggregate(source, baseline, mapping, *forms)
    assert result["graded_pair_count"] == 31
    assert result["agreement_exact"] < 1
    assert result["reviewers"]["A"]["summaries"]["all"]["query_count"] == 78
    assert result["reviewers"]["A"]["summaries"]["all"]["changed_count"] == 1
    assert result["reviewers"]["A"]["summaries"]["all"]["delta_ndcg30_avg_all_queries"] > 0
    assert result["reviewers"]["B"]["summaries"]["all"]["delta_ndcg30_avg_all_queries"] < 0
    assert result["reviewers"]["A"]["summaries"]["text_en"]["query_count"] == 78


def test_frozen_mapping_mismatch_rejected_even_with_filled_grades():
    source, baseline, mapping, forms = fixtures()
    for form in forms:
        for item in form["queries"][0]["items"]:
            item["grade"] = 0
    mapping["changed_queries"][0]["rescue_ids_private"][10] = 777
    with pytest.raises(ValueError, match="differs"):
        aggregate(source, baseline, mapping, *forms)



def test_preview_checks_are_cryptographically_bound(tmp_path):
    from scripts.eval_text_rescue_human import verify_images
    from scripts.eval_vlm_caption_shadow import hash_file

    images = tmp_path / "images"
    images.mkdir()
    f = images / "M-100.png"
    f.write_bytes(b"snapshot of private picture")
    mapping = {"media": {
        "100": {"blind_code": "M-100", "image_sha256": hash_file(f)},
    }}
    verify_images(mapping, tmp_path / "mapping_PRIVATE.json")
    f.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="modified"):
        verify_images(mapping, tmp_path / "mapping_PRIVATE.json")
