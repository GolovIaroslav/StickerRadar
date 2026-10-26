"""OCR-only inference prompt parsing and scoring contracts."""
from __future__ import annotations

from scripts.eval_vlm_ocr_only import PROMPT, evaluate, parse_ocr_output


def test_ocr_only_prompt_has_no_scene_description():
    assert "[NO_TEXT]" in PROMPT
    assert "Do not describe" in PROMPT


def test_strict_empty_response_sentinel():
    assert parse_ocr_output(" [NO_TEXT]\n") == ""
    assert parse_ocr_output("Привет\n") == "Привет"
    assert parse_ocr_output("NO TEXT") == ""
    assert parse_ocr_output("NO_TEXT") == ""
    assert parse_ocr_output("cat") == "cat"
    assert parse_ocr_output("no text here") == "no text here"


def test_eval_cer_and_failed_run_not_counted_as_blank():
    rows = [
        {"id": 1, "exit_code": 0, "visibility": "clear",
         "reference": "hello", "text": "hell"},
        {"id": 2, "exit_code": 0, "visibility": "clear",
         "reference": "cat", "text": "cat"},
        {"id": 3, "exit_code": 0, "visibility": "no_text",
         "reference": "", "text": ""},
        {"id": 4, "exit_code": 0, "visibility": "no_text",
         "reference": "", "text": "imagined"},
        {"id": 5, "exit_code": 2, "visibility": "no_text",
         "reference": "", "text": ""},
    ]
    result = evaluate(rows)
    assert result["inferences_ok"] == 4
    assert result["clear_exact"] == 1
    assert result["clear_total"] == 2
    assert result["weighted_CER_clear"] == .125
    assert result["no_text_total"] == 2
    assert result["no_text_blank"] == 1
