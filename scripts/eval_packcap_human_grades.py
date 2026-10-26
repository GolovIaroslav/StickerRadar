"""Evaluate independent blinded 0..3 relevance ratings for cap3 vs cap6.

Every unchanged top10 query contributes exactly zero to paired deltas. Only
queries with differing top10 lists need human grading; do not mistake this
for a population-level estimate or the original author's positive target.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file
from scripts.prepare_packcap_judgments import freeze_changed


def dcg(ids: list[int], grades: dict[int, int]) -> float:
    return sum(
        (2 ** grades[mid] - 1) / math.log2(rank + 1)
        for rank, mid in enumerate(ids[:10], 1)
    )


def query_metrics(cap3: list[int], cap6: list[int],
                  pool: list[int], relevance: dict[int, int]) -> dict:
    if set(cap3) | set(cap6) != set(pool) or set(relevance) != set(pool):
        raise ValueError("Missing candidate relevance grade")
    if any(type(g) is not int or g not in (0, 1, 2, 3)
           for g in relevance.values()):
        raise ValueError("Only explicit integer relevance grades 0..3 allowed")
    ideal = dcg(sorted(pool, key=lambda mid: -relevance[mid])[:10], relevance)
    a = dcg(cap3, relevance)
    b = dcg(cap6, relevance)
    p3 = sum(relevance[mid] >= 2 for mid in cap3[:10]) / 10
    p6 = sum(relevance[mid] >= 2 for mid in cap6[:10]) / 10
    return {
        "pooled_ndcg3_10": round(a / ideal, 6) if ideal else 0.0,
        "pooled_ndcg6_10": round(b / ideal, 6) if ideal else 0.0,
        "delta_pooled_ndcg_10": round((b-a) / ideal, 6) if ideal else 0.0,
        "delta_dcg_10": round(b-a, 6),
        "delta_precision_10_grade_ge_2": round(p6-p3, 6),
        "pooled_positive_items_grade_ge_2": sum(v>=2 for v in relevance.values()),
        "all_items_irrelevant": ideal == 0,
    }


def parse_reviewer(form: dict, reviewer: str, expected: list[dict],
                   mapping: dict[str, dict[int, str]]) -> dict[str, dict[int, int]]:
    if form.get("reviewer") != reviewer or form.get("stage") != "UNREVIEWED_BLIND_GRADED_PACKET":
        raise ValueError(f"Unexpected reviewer or schema: {reviewer}")
    cases = form.get("queries")
    if not isinstance(cases, list) or len(cases) != len(expected):
        raise ValueError(f"Missing reviewer {reviewer} cases")
    known = {q["key"]: q for q in expected}
    if len({q.get("query_code") for q in cases}) != len(cases):
        raise ValueError("Duplicate query code")
    rated = {}
    for case in cases:
        code = case["query_code"]
        if code not in known or case["query"] != known[code]["query"]:
            raise ValueError("Query identity or text modified")
        pool = known[code]["pool_ids_private"]
        refs = {mapping[code][mid]: mid for mid in pool}
        items = case.get("items")
        if not isinstance(items, list) or len(items) != len(pool):
            raise ValueError("Incomplete candidate pool")
        values = {}
        for item in items:
            media_code = item.get("media_code")
            if media_code not in refs or media_code in values:
                raise ValueError("Unexpected or duplicated candidate code")
            mid = refs[media_code]
            if item.get("image") != f"images/{media_code}.png":
                raise ValueError("Media image path was modified")
            grade = item.get("grade")
            if type(grade) is not int or grade not in (0, 1, 2, 3):
                raise ValueError(f"Blank or invalid grade: reviewer {reviewer} query {code}")
            values[media_code] = (mid, grade)
        if set(values) != set(refs):
            raise ValueError("Incomplete candidate ratings")
        rated[code] = {mid: grade for mid, grade in values.values()}
    return rated


def aggregate(data: dict, mapping: dict, a: dict, b: dict) -> dict:
    original, _ = freeze_changed(data)
    expected = mapping["queries"]
    if len(original) != len(expected):
        raise ValueError("Changed-query count drift")
    for q, source in zip(expected, original, strict=True):
        for field in ("key", "query", "cap3_ids_private",
                      "cap6_ids_private", "pool_ids_private"):
            if q[field] != source[field]:
                raise ValueError("Private query mapping is inconsistent with A/B")
    codes = {
        q["key"]: {mid: mapping["media"][str(mid)]["blind_code"]
                   for mid in q["pool_ids_private"]}
        for q in expected
    }
    rated = {
        "A": parse_reviewer(a, "A", expected, codes),
        "B": parse_reviewer(b, "B", expected, codes),
    }
    results = {"A": [], "B": []}
    agreement, total = 0, 0
    for case in expected:
        code = case["key"]
        for mid in case["pool_ids_private"]:
            total += 1
            agreement += rated["A"][code][mid] == rated["B"][code][mid]
        for reviewer in ("A", "B"):
            stats = query_metrics(
                case["cap3_ids_private"], case["cap6_ids_private"],
                case["pool_ids_private"], rated[reviewer][code],
            )
            results[reviewer].append({
                "query_code": code, "family": case["family"],
                "lang": case["lang"], **stats,
            })
    summaries = {}
    for reviewer, cases in results.items():
        summaries[reviewer] = {}
        for subset in ["all", "visual_en", "visual_ru",
                       "gif_en", "gif_ru", "text_en", "text_ru"]:
            all_cases = [q for q in data["queries"] if subset == "all"
                         or subset == f"{q['family']}_{q['lang']}"]
            changed = [q for q in cases if subset == "all"
                       or subset == f"{q['family']}_{q['lang']}"]
            n = len(all_cases)
            if n == 0:
                summaries[reviewer][subset] = {
                    "queries": 0, "changed_queries": 0,
                    "delta_ndcg10_avg_all_queries": None,
                    "delta_precision10_avg_all_queries": None,
                    "delta_dcg10_avg_all_queries": None,
                    "all_irrelevant_changed_queries": 0,
                }
                continue
            summaries[reviewer][subset] = {
                "queries": n, "changed_queries": len(changed),
                "delta_ndcg10_avg_all_queries": round(
                    sum(q["delta_pooled_ndcg_10"] for q in changed) / n, 6
                ),
                "delta_precision10_avg_all_queries": round(
                    sum(q["delta_precision_10_grade_ge_2"] for q in changed) / n, 6
                ),
                "delta_dcg10_avg_all_queries": round(
                    sum(q["delta_dcg_10"] for q in changed) / n, 6
                ),
                "all_irrelevant_changed_queries": sum(
                    q["all_items_irrelevant"] for q in changed
                ),
            }
    return {
        "reviewer_agreement_fraction": round(agreement/total, 6),
        "reviewer_agreement_cases": total,
        "summaries": summaries,
        "per_changed_query": results,
    }


def verify_packet_images(mapping: dict, mapping_path: Path, snapshot_hash: str) -> None:
    if mapping.get("snapshot_sha256") != snapshot_hash:
        raise ValueError("Grading packet snapshot differs from source A/B")
    for info in mapping["media"].values():
        path = mapping_path.parent / "images" / (info["blind_code"] + ".png")
        if not path.is_file() or hash_file(path) != info["image_sha256"]:
            raise ValueError(f"Blinded image missing or altered: {info['blind_code']}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("ablation", "private-mapping", "review-a", "review-b", "output"):
        p.add_argument("--"+field, type=Path, required=True)
    args = p.parse_args()
    ablation, map_path, a_path, b_path, output = (
        args.ablation.resolve(), args.private_mapping.resolve(),
        args.review_a.resolve(), args.review_b.resolve(), args.output.resolve()
    )
    if output.exists() or any(
        not path.is_file() for path in (ablation, map_path, a_path, b_path)
    ):
        p.error("All inputs must exist, result output must not exist")
    data = json.loads(ablation.read_text(encoding="utf-8"))
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    if mapping.get("source_ablation_sha256") != hash_file(ablation):
        p.error("Private mapping is not bound to original verified A/B")
    verify_packet_images(mapping, map_path, data["snapshot_sha256"])
    result = aggregate(
        data, mapping, json.loads(a_path.read_text(encoding="utf-8")),
        json.loads(b_path.read_text(encoding="utf-8")),
    )
    report = {
        "study": "packcap-independent-graded-relevance-v1",
        "status": "TWO_USER_SUPPLIED_GRADE_FORMS_SUBMITTED_NOT_PROOF_OF_HUMAN_ORIGIN",
        "ablation_sha256": hash_file(ablation),
        "private_mapping_sha256": hash_file(map_path),
        "review_files_sha256": [hash_file(a_path), hash_file(b_path)],
        "limitations": [
            "Original queries were assistant-authored, not sampled from real users",
            "Only differing top10 rankings judged; unchanged-query delta is exactly zero",
            "Pooled nDCG@10 uses only candidates in union of cap3 and cap6 top10",
            "Two self-reported reviewers; independence and human origin not verifiable by code",
            "No absolute nDCG for unchanged queries and no production deployment",
        ],
        **result,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                      encoding="utf-8")
    print(json.dumps(report["summaries"], ensure_ascii=False, indent=2))
    print("reviewer agreement", report["reviewer_agreement_fraction"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
