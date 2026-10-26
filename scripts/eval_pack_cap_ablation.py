"""Read-only controlled A/B of current per-pack cap (3), cap6, and no cap.

The shadow functions preserve every production ranking decision except the
single explicit set_count threshold. Model query vectors are cached across
variants for fair and efficient comparison. No production writes/deploy.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path

from scripts.eval_mixed_recall_depth import find_rank, score
from scripts.eval_vlm_caption_shadow import hash_file

CAPS = (3, 6, 999999)
CAP_MARKER = "if set_count.get(key, 0) >= 3:"


def shadow_search(search_module, cap: int):
    if cap < 1:
        raise ValueError("Pack cap must be at least 1")
    original = inspect.getsource(search_module.search)
    if original.count(CAP_MARKER) != 1:
        raise ValueError("Search cap source contract changed")
    new_source = original.replace(CAP_MARKER, f"if set_count.get(key, 0) >= {cap}:")
    namespace = dict(search_module.search.__globals__)
    exec(compile(new_source, f"shadow-pack-cap-{cap}", "exec"), namespace)
    return namespace[search_module.search.__name__]


class MemoEmbedder:
    """Memoize query encodings; no model contract or vector is modified."""
    def __init__(self, model):
        self.model = model
        self.model_name = getattr(model, "model_name", None)
        self.memo = {}

    def model_id(self):
        return self.model.model_id()

    def embed_text(self, query, *, is_query=None):
        key = (query, is_query)
        if key not in self.memo:
            if is_query is None:
                self.memo[key] = self.model.embed_text(query)
            else:
                self.memo[key] = self.model.embed_text(query, is_query=is_query)
        return self.memo[key]


def run_queries(cases: list[dict], functions: dict[int, object]) -> tuple[list[dict], list[dict]]:
    outcomes, drifts = [], []
    for i, case in enumerate(cases, 1):
        by_cap = {}
        for cap, search_fn in functions.items():
            hits = search_fn(case["query"], top_k=50, media_kind=None, active_only=True)
            ids = [hit.media_id for hit in hits]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate media IDs")
            packs = [hit.set_short_name or f"__single_{hit.media_id}" for hit in hits]
            by_cap[str(cap)] = {
                "rank": find_rank(ids, case["target_id"]),
                "top10": ids[:10],
                "unique_packs_top10": len(set(packs[:10])),
                "highest_pack_count_top10": max(
                    (packs[:10].count(pack) for pack in set(packs[:10])), default=0
                ),
            }
            if cap == 3 and ids != case["top50"]:
                drifts.append({
                    "family": case["family"], "lang": case["lang"],
                    "target_id": case["target_id"],
                    "expected": case["top50"][:10], "actual": ids[:10],
                })
        outcomes.append({
            "family": case["family"], "lang": case["lang"],
            "query": case["query"], "target_id": case["target_id"],
            "by_cap": by_cap,
        })
        if i % 10 == 0 or i == len(cases):
            print(f"ablation {i}/{len(cases)}, parity drifts={len(drifts)}", flush=True)
    return outcomes, drifts


def summarise(rows: list[dict]) -> dict:
    labels = ["text_en", "text_ru", "visual_en", "visual_ru",
              "gif_en", "gif_ru", "all"]
    result = {}
    for label in labels:
        subset = [q for q in rows if label == "all"
                  or label == f"{q['family']}_{q['lang']}"]
        result[label] = {}
        for cap in CAPS:
            vals = [{
                "target_id": q["target_id"], "query": q["query"],
                "family": q["family"], "lang": q["lang"],
                "rank": q["by_cap"][str(cap)]["rank"],
            } for q in subset]
            metrics = score(vals)
            metrics["average_unique_packs_top10"] = round(
                sum(q["by_cap"][str(cap)]["unique_packs_top10"]
                    for q in subset) / len(subset), 4
            ) if subset else None
            metrics["average_peak_same_pack_top10"] = round(
                sum(q["by_cap"][str(cap)]["highest_pack_count_top10"]
                    for q in subset) / len(subset), 4
            ) if subset else None
            result[label][str(cap)] = metrics
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("db-snapshot", "depth-report", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    snapshot, prior, output = (
        args.db_snapshot.resolve(), args.depth_report.resolve(), args.output.resolve()
    )
    if any(not p.is_file() for p in (snapshot, prior)) or output.exists():
        parser.error("Inputs must exist and output must be unused")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must be private snapshot")
    data = json.loads(prior.read_text(encoding="utf-8"))
    if data["study"] != "mixed-depth-recall-v1" or data["snapshot_sha256"] != hash_file(snapshot):
        parser.error("Frozen baseline and snapshot disagree")
    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Application configuration mismatch")
    start = time.monotonic()
    try:
        image = MemoEmbedder(get_shared_embedder())
        text = MemoEmbedder(get_shared_text_embedder())
        variants = {}
        for cap in CAPS:
            fn = shadow_search(search, cap)
            fn.__globals__["_get_embedder"] = lambda: image
            fn.__globals__["_get_text_embedder"] = lambda: text
            variants[cap] = fn
        rows, drifts = run_queries(data["queries"], variants)
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    result = {
        "study": "mixed-pack-cap-ablation-v1",
        "source_depth_sha256": hash_file(prior),
        "snapshot_sha256": hash_file(snapshot),
        "modified_source_clause_only": CAP_MARKER,
        "caps": CAPS,
        "baseline_drift_count": len(drifts), "baseline_drifts": drifts,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "groups": summarise(rows), "queries": rows,
        "limitations": [
            "Assistant-curated one-positive labels; pack diversity does not equal relevance",
            "Shadow AST compiles a copy of the trusted search function, not production",
            "Increasing pack cap may flood same-pack near-duplicates in real bot",
            "No human multiple-positive graded judgments or independent test set",
        ],
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    for group, variants in result["groups"].items():
        print(group, {k: {
            "top1": v["hits"]["@1"], "top10": v["hits"]["@10"],
            "top50": v["hits"]["@50"],
            "unique_packs": v["average_unique_packs_top10"],
        } for k, v in variants.items()})
    print("source parity drifts", len(drifts), "elapsed", result["elapsed_seconds"])
    return 0 if not drifts else 2


if __name__ == "__main__":
    raise SystemExit(main())
