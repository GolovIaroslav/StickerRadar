"""Graded A/B metrics require complete, untampered independent rating forms."""
from __future__ import annotations

import pytest

from scripts.eval_packcap_human_grades import (
    aggregate,
    parse_reviewer,
    query_metrics,
)
from scripts.prepare_packcap_judgments import blank_card, freeze_changed
from tests.test_prepare_packcap_judgments import fixture_ablation


def test_ndcg_prefers_relevant_new_candidate_and_graded_precision():
    r = query_metrics(
        [1, 2, 3, 4], [1, 3, 4, 5], [1, 2, 3, 4, 5],
        {1: 0, 2: 0, 3: 0, 4: 0, 5: 3},
    )
    assert r["delta_pooled_ndcg_10"] > 0
    assert r["delta_dcg_10"] > 0
    assert r["delta_precision_10_grade_ge_2"] == .1
    assert r["pooled_positive_items_grade_ge_2"] == 1
    zero = query_metrics([1], [2], [1, 2], {1: 0, 2: 0})
    assert zero["delta_pooled_ndcg_10"] == 0
    assert zero["all_items_irrelevant"] is True
    with pytest.raises(ValueError, match="Missing"):
        query_metrics([1], [2], [1, 2], {1: 2})
    with pytest.raises(ValueError, match="explicit"):
        query_metrics([1], [2], [1, 2], {1: True, 2: 0})


def fixtures():
    ablation = fixture_ablation()
    changed, pool = freeze_changed(ablation)
    codes = {mid: f"M-{mid}" for mid in pool}
    mapping = {
        "queries": changed,
        "media": {str(mid): {"blind_code": codes[mid]} for mid in pool},
    }
    forms = []
    for reviewer, seed in (("A", 1), ("B", 2)):
        forms.append({
            "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
            "reviewer": reviewer,
            "queries": [blank_card(q, codes, seed) for q in changed],
        })
    return ablation, mapping, forms


def test_empty_and_forged_grades_fail_closed():
    ablation, mapping, forms = fixtures()
    codes = {
        q["key"]: {mid: mapping["media"][str(mid)]["blind_code"]
                   for mid in q["pool_ids_private"]}
        for q in mapping["queries"]
    }
    with pytest.raises(ValueError, match="Blank"):
        parse_reviewer(forms[0], "A", mapping["queries"], codes)
    form = forms[0]
    for item in form["queries"][0]["items"]:
        item["grade"] = 3
    form["queries"][0]["items"][0]["image"] = "images/altered.png"
    with pytest.raises(ValueError, match="image path"):
        parse_reviewer(form, "A", mapping["queries"], codes)


def test_aggregate_paired_delta_and_disagreement():
    ablation, mapping, forms = fixtures()
    for item in forms[0]["queries"][0]["items"]:
        item["grade"] = 3 if item["media_code"] == "M-5" else 0
    for item in forms[1]["queries"][0]["items"]:
        item["grade"] = 0
    report = aggregate(ablation, mapping, *forms)
    assert report["reviewer_agreement_cases"] == 5
    assert report["reviewer_agreement_fraction"] == .8
    assert report["summaries"]["A"]["all"]["queries"] == 78
    assert report["summaries"]["A"]["all"]["changed_queries"] == 1
    assert report["summaries"]["A"]["all"]["delta_ndcg10_avg_all_queries"] > 0
    assert report["summaries"]["B"]["all"]["delta_ndcg10_avg_all_queries"] == 0
    assert report["per_changed_query"]["A"][0]["delta_pooled_ndcg_10"] > 0


def test_aggregate_rejects_private_mapping_mismatch():
    ablation, mapping, forms = fixtures()
    mapping["queries"][0]["cap6_ids_private"] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="mapping is inconsistent"):
        aggregate(ablation, mapping, *forms)



def test_packet_images_are_hash_verified_before_grading(tmp_path):
    from scripts.eval_packcap_human_grades import verify_packet_images
    from scripts.eval_vlm_caption_shadow import hash_file

    images = tmp_path / "images"
    images.mkdir()
    data = images / "M-001.png"
    data.write_bytes(b"first image")
    mapping = {
        "snapshot_sha256": "snapshot",
        "media": {"10": {
            "blind_code": "M-001", "image_sha256": hash_file(data),
        }},
    }
    verify_packet_images(mapping, tmp_path / "mapping_PRIVATE.json", "snapshot")
    with pytest.raises(ValueError, match="snapshot"):
        verify_packet_images(mapping, tmp_path / "mapping_PRIVATE.json", "changed")
    data.write_bytes(b"silently changed image")
    with pytest.raises(ValueError, match="altered"):
        verify_packet_images(mapping, tmp_path / "mapping_PRIVATE.json", "snapshot")
