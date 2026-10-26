"""Score two independent, fully labeled, blinded text-rescue top30 reviews.

A result is never created from blank forms. nDCG is explicitly pooled over
the union of baseline/rescued first 30, not a complete collection judgment.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file
from scripts.prepare_text_rescue_review import CUTOFF, freeze_changed


def dcg(ids: list[int], grades: dict[int, int]) -> float:
    return sum((2 ** grades[mid] - 1) / math.log2(rank + 1)
               for rank, mid in enumerate(ids[:CUTOFF], 1))


def quality(case: dict, grades: dict[int, int]) -> dict:
    a = case["baseline_ids_private"]
    b = case["rescue_ids_private"]
    pool = case["pool_ids_private"]
    if set(grades) != set(pool) or len(a) != CUTOFF or len(b) != CUTOFF:
        raise ValueError("Incomplete graded candidate pool")
    if any(type(grade) is not int or grade not in (0, 1, 2, 3)
           for grade in grades.values()):
        raise ValueError("Expected integer grades 0..3")
    ideal = dcg(sorted(pool, key=lambda mid: (-grades[mid], mid))[:CUTOFF], grades)
    original = dcg(a, grades)
    rescued = dcg(b, grades)
    n_positive = sum(grades[mid] >= 2 for mid in pool)
    metrics = {
        "pooled_ndcg30_original": original / ideal if ideal else None,
        "pooled_ndcg30_rescue": rescued / ideal if ideal else None,
        "delta_pooled_ndcg30": (rescued - original) / ideal if ideal else 0.0,
        "dcg30_original": original, "dcg30_rescue": rescued,
        "delta_dcg30": rescued - original,
        "precision30_original": sum(grades[mid] >= 2 for mid in a) / CUTOFF,
        "precision30_rescue": sum(grades[mid] >= 2 for mid in b) / CUTOFF,
        "relevant_in_union": n_positive,
        "pooled_recall30_original": (
            sum(grades[mid] >= 2 for mid in a) / n_positive if n_positive else None
        ),
        "pooled_recall30_rescue": (
            sum(grades[mid] >= 2 for mid in b) / n_positive if n_positive else None
        ),
    }
    metrics["delta_precision30"] = (
        metrics["precision30_rescue"] - metrics["precision30_original"]
    )
    return {key: round(value, 7) if isinstance(value, float) else value
            for key, value in metrics.items()}


def parse_reviewer(form: dict, reviewer: str, cases: list[dict],
                   media: dict[str, dict]) -> dict[str, dict[int, int]]:
    if (form.get("stage") != "INDEPENDENT_HUMAN_GRADES_EMPTY"
            or form.get("reviewer") != reviewer
            or form.get("cutoff") != CUTOFF):
        raise ValueError(f"Incorrect reviewer schema {reviewer}")
    entries = form.get("queries")
    expected = {case["key"]: case for case in cases}
    if not isinstance(entries, list) or len(entries) != len(expected):
        raise ValueError(f"Missing reviewer {reviewer} query cases")
    results = {}
    for entry in entries:
        code = entry.get("query_code")
        if code not in expected or code in results:
            raise ValueError("Unknown or duplicated query code")
        case = expected[code]
        if entry.get("query") != case["query"]:
            raise ValueError("Original query changed")
        candidates = {
            media[str(mid)]["blind_code"]: mid for mid in case["pool_ids_private"]
        }
        items = entry.get("items")
        if not isinstance(items, list) or len(items) != len(candidates):
            raise ValueError("Missing candidate scores")
        rating = {}
        for item in items:
            blind_code = item.get("media_code")
            if blind_code not in candidates or blind_code in rating:
                raise ValueError("Unknown or duplicated blinded media")
            if item.get("image") != f"images/{blind_code}.png":
                raise ValueError("Blinded image identity changed")
            grade = item.get("grade")
            if type(grade) is not int or grade not in (0, 1, 2, 3):
                raise ValueError(f"Blank or invalid grade reviewer={reviewer} query={code}")
            rating[blind_code] = grade
        if set(rating) != set(candidates):
            raise ValueError("Candidate pool is incomplete")
        results[code] = {candidates[k]: value for k, value in rating.items()}
    return results


def aggregate(source: dict, baseline: dict, mapping: dict,
              form_a: dict, form_b: dict) -> dict:
    frozen, ids = freeze_changed(source, baseline)
    if mapping.get("study") != "text-rescue-human-top30-v1":
        raise ValueError("Wrong private mapping study")
    if mapping.get("cutoff") != CUTOFF or mapping.get("changed_queries") != frozen:
        raise ValueError("Graded packet differs from frozen rankings")
    if {int(mid) for mid in mapping["media"]} != ids:
        raise ValueError("Missing media in private mapping")
    ratings = {
        "A": parse_reviewer(form_a, "A", frozen, mapping["media"]),
        "B": parse_reviewer(form_b, "B", frozen, mapping["media"]),
    }
    grade_pairs = [
        (ratings["A"][case["key"]][mid], ratings["B"][case["key"]][mid])
        for case in frozen for mid in case["pool_ids_private"]
    ]
    by_reviewer = {}
    for reviewer in ("A", "B"):
        rows = []
        for case in frozen:
            values = quality(case, ratings[reviewer][case["key"]])
            rows.append({
                "query_code": case["key"], "family": case["family_private"],
                "lang": case["lang_private"], **values,
            })
        summaries = {}
        for group in ("all", "text_en", "visual_en", "gif_en",
                      "text_ru", "visual_ru", "gif_ru"):
            subset = [row for row in rows if group == "all"
                      or f"{row['family']}_{row['lang']}" == group]
            total = sum(
                group == "all" or f"{row['family']}_{row['lang']}" == group
                for row in source["rows"]
            )
            summaries[group] = {
                "query_count": total, "changed_count": len(subset),
                "delta_ndcg30_avg_all_queries": (
                    round(sum(row["delta_pooled_ndcg30"] for row in subset) / total, 7)
                    if total else None
                ),
                "delta_precision30_avg_all_queries": (
                    round(sum(row["delta_precision30"] for row in subset) / total, 7)
                    if total else None
                ),
                "delta_dcg30_avg_all_queries": (
                    round(sum(row["delta_dcg30"] for row in subset) / total, 7)
                    if total else None
                ),
            }
        by_reviewer[reviewer] = {"summaries": summaries, "changed_queries": rows}
    return {
        "graded_pair_count": len(grade_pairs),
        "agreement_exact": round(
            sum(a == b for a, b in grade_pairs) / len(grade_pairs), 7
        ),
        "mean_absolute_grade_difference": round(
            sum(abs(a-b) for a, b in grade_pairs) / len(grade_pairs), 7
        ),
        "reviewers": by_reviewer,
    }



def verify_images(mapping: dict, mapping_file: Path) -> None:
    for info in mapping["media"].values():
        path = mapping_file.parent / "images" / (info["blind_code"] + ".png")
        if not path.is_file() or hash_file(path) != info["image_sha256"]:
            raise ValueError(f"Missing or modified private preview: {info['blind_code']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "rescue", "mapping", "review-a", "review-b", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paths = [
        args.baseline.resolve(), args.rescue.resolve(), args.mapping.resolve(),
        args.review_a.resolve(), args.review_b.resolve(),
    ]
    out = args.output.resolve()
    if any(not path.is_file() for path in paths) or out.exists():
        parser.error("Input file missing or result path already exists")
    if out.parent != paths[2].parent or out.suffix != ".json":
        parser.error("Score output must be a new JSON file in the private review packet")
    if len(set(paths)) != len(paths):
        parser.error("Input file paths must all be distinct")
    baseline = json.loads(paths[0].read_text(encoding="utf-8"))
    source = json.loads(paths[1].read_text(encoding="utf-8"))
    mapping = json.loads(paths[2].read_text(encoding="utf-8"))
    if (mapping.get("baseline_sha256") != hash_file(paths[0])
            or mapping.get("rescue_sha256") != hash_file(paths[1])
            or mapping.get("snapshot_sha256") != source.get("snapshot_sha256")):
        parser.error("Private mapping does not match frozen experiment sources")
    verify_images(mapping, paths[2])
    result = aggregate(
        source, baseline, mapping,
        json.loads(paths[3].read_text(encoding="utf-8")),
        json.loads(paths[4].read_text(encoding="utf-8")),
    )
    output = {
        "study": "text-rescue-human-graded-top30-v1",
        "status": "TWO_SUBMITTED_REVIEW_FORMS_NOT_PROOF_OF_HUMAN_ORIGIN",
        "source_fingerprints": {
            "baseline_sha256": hash_file(paths[0]),
            "rescue_sha256": hash_file(paths[1]),
            "private_mapping_sha256": hash_file(paths[2]),
            "review_a_sha256": hash_file(paths[3]),
            "review_b_sha256": hash_file(paths[4]),
        },
        "limitations": [
            "Source search queries are assistant-authored, not real user traffic",
            "Reviewers' identity, independence and human origin are self-reported",
            "Only fourteen changed query pools are annotated; all other delta terms zero",
            "Ideal DCG is normalized over the union of the two top30 lists ONLY",
            "Media preview is a still for static and sampled frames for animated",
            "Neither live SQLite nor production search is changed",
        ],
        **result,
    }
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "study": output["study"], "graded_pairs": result["graded_pair_count"],
        "agreement_exact": result["agreement_exact"],
        "summaries": {
            reviewer: result["reviewers"][reviewer]["summaries"]
            for reviewer in ("A", "B")
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
