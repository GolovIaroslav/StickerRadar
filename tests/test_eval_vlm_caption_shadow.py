"""Unit checks for the bounded local VLM/OCR shadow evaluator."""
from __future__ import annotations

from scripts.eval_vlm_caption_shadow import (
    PROMPT,
    edit_distance,
    extract_response,
    select_sample,
    summary,
)


def test_fixed_stratified_sample_no_label_reuse():
    items = [
        *({"id": i, "visibility": "clear", "label": f"label-{i}"}
          for i in range(30)),
        *({"id": i, "visibility": "no_text", "label": ""}
          for i in range(100, 120)),
        *({"id": i, "visibility": "partial", "label": "unknown"}
          for i in range(200, 205)),
    ]
    first = select_sample(items)
    assert first == select_sample(items)
    assert len(first) == 12
    assert sum(x["visibility"] == "clear" for x in first) == 8
    assert sum(x["visibility"] == "no_text" for x in first) == 4
    assert len({x["id"] for x in first}) == 12


def test_edit_distance_known_pairs():
    assert edit_distance("", "") == 0
    assert edit_distance("кошка", "кошка") == 0
    assert edit_distance("cat", "cut") == 1
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert edit_distance("kitten", "sitting") == 3


def test_extract_response_strict_json_only():
    assert extract_response('intro\n{"visible_text":"кот"}\n') == {
        "visible_text": "кот"
    }
    assert extract_response('not json') == {}
    assert extract_response('{"visible_text":}') == {}
    assert extract_response('["something"]') == {}


def test_summary_cer_and_false_text():
    rows = [
        {"visibility": "clear", "reference": "cat", "model_text": "cat",
         "stored_ocr": "car"},
        {"visibility": "clear", "reference": "dogs", "model_text": "dog",
         "stored_ocr": "dogs"},
        {"visibility": "no_text", "reference": "", "model_text": "",
         "stored_ocr": "watermark"},
        {"visibility": "no_text", "reference": "", "model_text": "hallucination",
         "stored_ocr": ""},
    ]
    report = summary(rows)
    assert report["clear"] == 2
    assert report["no_text"] == 2
    assert report["model_text"]["exact_clear"] == 1
    assert report["stored_ocr"]["exact_clear"] == 1
    assert report["model_text"]["weighted_CER_clear"] == round(1 / 7, 5)
    assert report["stored_ocr"]["weighted_CER_clear"] == round(1 / 7, 5)
    assert report["model_text"]["blank_correct"] == 1
    assert report["stored_ocr"]["blank_correct"] == 1


def test_prompt_does_not_mention_specific_correct_ids():
    assert "visible_text" in PROMPT
    assert "conversational_intent" in PROMPT
    assert "871" not in PROMPT
