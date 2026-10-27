"""Read-only paired RU/EN retrieval audit on the frozen assistant-curated set.

Pairs share a preselected media target, NOT necessarily identical semantics.
Rank differences and top-K overlaps are descriptive, not relevance labels.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file

FAMILIES = ("text", "visual", "gif")
CUTOFFS = (1, 5, 10, 30, 50)


def pair_queries(data: dict, *, expected_pairs: int = 39) -> list[dict]:
    if data.get("study") != "mixed-depth-recall-v1":
        raise ValueError("Wrong frozen retrieval study")
    queries = data.get("queries")
    if not isinstance(queries, list) or len(queries) != expected_pairs * 2:
        raise ValueError("Incorrect bilingual query count")
    groups: dict[tuple[str, int], dict] = defaultdict(dict)
    for row in queries:
        family, lang, target = row["family"], row["lang"], row["target_id"]
        if family not in FAMILIES or lang not in ("ru", "en") or type(target) is not int:
            raise ValueError("Unknown family, language or target ID")
        ids = row["top50"]
        if not isinstance(ids, list) or len(ids) != 50 or len(set(ids)) != 50:
            raise ValueError("Frozen result list is not a unique top-50")
        rank = row["rank"]
        actual = ids.index(target) + 1 if target in ids else None
        if rank != actual:
            raise ValueError("Target rank is inconsistent with stored top-50")
        key = family, target
        if lang in groups[key]:
            raise ValueError("Duplicate bilingual query")
        groups[key][lang] = row

    if len(groups) != expected_pairs or any(set(pair) != {"ru", "en"} for pair in groups.values()):
        raise ValueError("Incomplete aligned RU/EN query pairs")
    result = []
    for (family, target), pair in sorted(groups.items()):
        ru, en = pair["ru"], pair["en"]
        ranks = {"ru": ru["rank"], "en": en["rank"]}
        lists = {"ru": ru["top50"], "en": en["top50"]}
        result.append({
            "family": family, "target_id": target,
            "queries": {"ru": ru["query"], "en": en["query"]},
            "rank": ranks,
            "en_minus_ru_rank": (en["rank"] or 51) - (ru["rank"] or 51),
            "shared_top": {
                str(k): len(set(lists["ru"][:k]) & set(lists["en"][:k]))
                for k in CUTOFFS
            },
        })
    return result


def summarize(rows: list[dict]) -> dict:
    output = {}
    for family in (*FAMILIES, "all"):
        subset = [x for x in rows if family == "all" or x["family"] == family]
        if not subset:
            raise ValueError("Empty bilingual query family")
        stats = {"pairs": len(subset)}
        for lang in ("ru", "en"):
            stats[lang] = {
                "target_hit_at": {
                    str(k): sum(x["rank"][lang] is not None and x["rank"][lang] <= k
                                for x in subset)
                    for k in CUTOFFS
                },
            }
        stats["mean_shared_top"] = {
            str(k): round(sum(x["shared_top"][str(k)] for x in subset) / len(subset), 3)
            for k in CUTOFFS
        }
        stats["rank_preference"] = {
            "ru_better": sum(x["en_minus_ru_rank"] > 0 for x in subset),
            "en_better": sum(x["en_minus_ru_rank"] < 0 for x in subset),
            "equal": sum(x["en_minus_ru_rank"] == 0 for x in subset),
        }
        output[family] = stats
    return output


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    baseline, snapshot, output = (
        args.baseline.resolve(), args.snapshot.resolve(), args.output.resolve()
    )
    if not baseline.is_file() or not snapshot.is_file() or output.exists():
        p.error("Frozen inputs required, output must not exist")
    if output.parent != snapshot.parent.parent / "20261027-bilingual-parity-v1":
        p.error("Only a new private bilingual-parity study directory is allowed")
    data = json.loads(baseline.read_text(encoding="utf-8"))
    if data.get("snapshot_sha256") != hash_file(snapshot):
        p.error("Frozen SQLite and baseline disagree")
    rows = pair_queries(data)
    result = {
        "study": "paired-target-language-consistency-v1",
        "status": "EXPLORATORY_ASSISTANT_CURATED",
        "snapshot_sha256": data["snapshot_sha256"],
        "baseline_sha256": hash_file(baseline),
        "summary": summarize(rows),
        "pairs": rows,
        "limitations": [
            "Human-independent query quality is NOT demonstrated: prompts are assistant-authored",
            "RU and EN may have differing intent, not literal translation equivalence",
            "Top-K overlap is agreement, not relevance; either list can contain bad results",
            "Target hit uses a single potentially mistaken label (#681 disputed)",
            "No model, FTS, cache, inference server, or source SQLite is changed",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    os.chmod(output, 0o600)
    print(json.dumps({
        "pairs": len(rows),
        "target_hit10_text_ru": result["summary"]["text"]["ru"]["target_hit_at"]["10"],
        "target_hit10_text_en": result["summary"]["text"]["en"]["target_hit_at"]["10"],
        "mean_text_shared10": result["summary"]["text"]["mean_shared_top"]["10"],
        "path": str(output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
