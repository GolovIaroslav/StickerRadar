"""Evaluate two submitted grades for one previously disputed label.

No target-label changes are made automatically. This only records reviewer
agreement or disagreement on suitability for the original English query.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file


def parse_grade(mapping: dict, submission: dict, reviewer: str) -> int:
    if (submission.get("stage") != "UNREVIEWED_BLIND_GRADED_PACKET"
            or submission.get("reviewer") != reviewer
            or submission.get("grading_scale") != [0, 1, 2, 3]):
        raise ValueError(f"Incorrect reviewer {reviewer} form schema")
    questions = submission.get("queries")
    if not isinstance(questions, list) or len(questions) != 1:
        raise ValueError("Expected exactly one blinded label question")
    question = questions[0]
    if (question.get("query_code") != "Q-001"
            or question.get("query") != mapping["original_en_query"]):
        raise ValueError("The original English query changed")
    items = question.get("items")
    if not isinstance(items, list) or len(items) != 1:
        raise ValueError("Expected exactly one blinded candidate")
    item = items[0]
    if (item.get("media_code") != mapping["code"]
            or item.get("image") != f"images/{mapping['code']}.png"):
        raise ValueError("The blinded media code changed")
    grade = item.get("grade")
    if type(grade) is not int or grade not in (0, 1, 2, 3):
        raise ValueError("Human relevance grade is blank or invalid")
    return grade


def adjudicate(mapping: dict, form_a: dict, form_b: dict) -> dict:
    if mapping.get("study") != "single-label-relevance-adjudication-v1":
        raise ValueError("Unexpected adjudication packet")
    a = parse_grade(mapping, form_a, "A")
    b = parse_grade(mapping, form_b, "B")
    if a >= 2 and b >= 2:
        decision = "BOTH_REVIEWERS_FIND_RELEVANT"
    elif a < 2 and b < 2:
        decision = "BOTH_REVIEWERS_FIND_WEAK_OR_UNSUITABLE"
    else:
        decision = "REVIEWERS_DISAGREE_ON_RELEVANCE"
    return {
        "study": "single-label-human-suitability-report-v1",
        "status": "SUBMITTED_HUMAN_ORIGIN_NOT_VERIFIED",
        "target_id_private": mapping["target_id_private"],
        "original_query": mapping["original_en_query"],
        "grades": {"A": a, "B": b},
        "agreement_exact": a == b,
        "relevance_threshold": 2,
        "verdict": decision,
        "limitations": [
            "Only one assistant-origin query/target, chosen post-hoc",
            "Cannot establish reviewer independence, expertise or human origin from JSON",
            "A relevance rating is not an OCR correction or a substitute query",
            "No corpus edits or search/index changes are performed",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mapping", "corpus", "snapshot", "review-a", "review-b", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    paths = {
        name: getattr(a, name.replace("-", "_")).resolve()
        for name in ("mapping", "corpus", "snapshot", "review-a", "review-b", "output")
    }
    if any(not file.is_file() for name, file in paths.items() if name != "output"):
        parser.error("Adjudication inputs must exist")
    if paths["output"].exists() or paths["output"].parent != paths["mapping"].parent:
        parser.error("Only a fresh output inside the private review packet is allowed")
    if Path(os.environ.get("DB_PATH", "")).resolve() != paths["snapshot"]:
        parser.error("DB_PATH must refer to the frozen local SQLite snapshot")
    mapping = json.loads(paths["mapping"].read_text(encoding="utf-8"))
    if (mapping.get("snapshot_sha256") != hash_file(paths["snapshot"])
            or mapping.get("original_corpus_sha256") != hash_file(paths["corpus"])):
        parser.error("Frozen corpus or SQLite identity has changed")
    preview = paths["mapping"].parent / "images" / f"{mapping['code']}.png"
    if not preview.is_file() or hash_file(preview) != mapping["preview_sha256"]:
        parser.error("Reviewed image is missing or altered")
    report = adjudicate(
        mapping,
        json.loads(paths["review-a"].read_text(encoding="utf-8")),
        json.loads(paths["review-b"].read_text(encoding="utf-8")),
    )
    report["fingerprints"] = {
        name: hash_file(paths[name])
        for name in ("mapping", "corpus", "snapshot", "review-a", "review-b")
    }
    with paths["output"].open("x", encoding="utf-8") as writer:
        json.dump(report, writer, ensure_ascii=False, indent=2)
        writer.write("\n")
    os.chmod(paths["output"], 0o600)
    print(json.dumps({
        "verdict": report["verdict"], "grades": report["grades"]
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
