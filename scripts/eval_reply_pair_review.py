"""Compare baseline and shadow reply rankings against genuine, local human grades.

Uses only already frozen blind review selection; never generates ratings.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def compare(private: dict, filled: dict) -> dict:
    """Paired top-1 human grades; missing assessments cannot count as wins."""
    if filled.get("stage") != "UNREVIEWED_BLIND_GRADED_PACKET":
        raise ValueError("Unexpected reviewer packet format")
    expected = {p["media_code"]: p for p in private["pairs"]}
    if len(expected) != len(private["pairs"]):
        raise ValueError("Duplicate media codes in private key")
    grades = {}
    for query in filled.get("queries", []):
        for item in query.get("items", []):
            code = item.get("media_code")
            if code in grades or code not in expected:
                raise ValueError("Unknown or duplicate media code")
            score = item.get("grade")
            if score is not None and (type(score) is not int or score not in (0, 1, 2, 3)):
                raise ValueError("Human grade must be 0..3 or null")
            grades[code] = score
    if grades.keys() != expected.keys():
        raise ValueError("Reviewer packet has missing or extra pairs")
    by_source = defaultdict(dict)
    for code, pair in expected.items():
        by_source[pair["source_id"]][pair["reply_id"]] = {
            "grade": grades[code], "pair": pair,
        }
    summary = {"reviewer": filled.get("reviewer"), "total_pairs": len(grades),
               "graded_pairs": sum(x is not None for x in grades.values()),
               "complete_sources": 0, "missing_sources": 0,
               "compared_sources": 0, "identical_top1": 0,
               "baseline_wins": 0, "shadow_wins": 0, "ties": 0,
               "by_category": {}, "pairs": []}
    buckets = defaultdict(lambda: {
        "compared_sources": 0, "identical_top1": 0,
        "baseline_wins": 0, "shadow_wins": 0, "ties": 0,
    })
    for source_id, items in by_source.items():
        baseline = next((v for v in items.values() if v["pair"]["baseline_rank"] == 1), None)
        shadow = next((v for v in items.values() if v["pair"]["contrastive_rank"] == 1), None)
        if baseline is None or shadow is None:
            raise ValueError(f"Top-1 candidate is absent from the frozen packet: {source_id}")
        cat = "unseen" if baseline["pair"]["source_kind"] == "unseen" else "known"
        if baseline["grade"] is None or shadow["grade"] is None:
            summary["missing_sources"] += 1
            continue
        summary["complete_sources"] += 1
        if baseline["pair"]["reply_id"] == shadow["pair"]["reply_id"]:
            # Choosing the same media is not an independent win or a human
            # preference tie between distinct responses.
            winner = "identical_top1"
        else:
            summary["compared_sources"] += 1
            buckets[cat]["compared_sources"] += 1
            winner = (
                "baseline_wins" if baseline["grade"] > shadow["grade"]
                else "shadow_wins" if shadow["grade"] > baseline["grade"]
                else "ties"
            )
        summary[winner] += 1
        buckets[cat][winner] += 1
        summary["pairs"].append({
            "source_id": source_id, "category": cat, "winner": winner,
            "baseline_grade": baseline["grade"], "shadow_grade": shadow["grade"],
        })
    summary["by_category"] = dict(buckets)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--filled", type=Path, required=True)
    args = parser.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    filled = json.loads(args.filled.read_text(encoding="utf-8"))
    print(json.dumps(compare(key, filled), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
