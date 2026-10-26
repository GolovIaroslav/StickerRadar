"""Single-variable read-only ablation: weak fuzzy OCR must not flip fusion branch.

Only modifies the condition choosing the existing calibrated fuzzy path,
not OCR matching, embeddings, model weights, pack cap, or lexical ranks.
Labels are assistant-curated and cannot establish real-world relevance.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

from scripts.eval_mixed_recall_depth import score
from scripts.eval_pack_cap_ablation import MemoEmbedder
from scripts.eval_vlm_caption_shadow import hash_file

BEFORE = "if ocr_lexical:"
AFTER = "if ocr_lexical and max(ocr_lexical.values()) >= 0.55:"


def shadow_variant(module: Any, *, weak_fuzzy_gate: bool):
    original = inspect.getsource(module.search)
    if original.count(BEFORE) != 1:
        raise ValueError("Fuzzy branch source contract changed")
    body = original.replace(BEFORE, AFTER) if weak_fuzzy_gate else original
    namespace = dict(module.search.__globals__)
    exec(compile(body, "shadow-weak-fuzzy-gate", "exec"), namespace)
    return namespace[module.search.__name__]


def evaluate_cases(cases: list[dict], baseline, gated) -> tuple[list[dict], list[dict]]:
    rows, drifts = [], []
    for i, case in enumerate(cases, 1):
        old = baseline(case["query"], top_k=50, media_kind=None, active_only=True)
        new = gated(case["query"], top_k=50, media_kind=None, active_only=True)
        ids = [hit.media_id for hit in old]
        new_ids = [hit.media_id for hit in new]
        if ids != case["top50"]:
            drifts.append({
                "case": f"{case['family']}/{case['lang']}/{case['target_id']}",
                "expected": case["top50"][:10], "actual": ids[:10],
            })
        if len(ids) != len(set(ids)) or len(new_ids) != len(set(new_ids)):
            raise ValueError("Duplicate ranked candidate ID")
        target = case["target_id"]
        rows.append({
            "family": case["family"], "lang": case["lang"], "target_id": target,
            "query": case["query"], "original_rank": (
                ids.index(target) + 1 if target in ids else None
            ), "gated_rank": (
                new_ids.index(target) + 1 if target in new_ids else None
            ),
            "changed_top10": ids[:10] != new_ids[:10],
            "original_top10": ids[:10], "gated_top10": new_ids[:10],
            "new_in_top10": [mid for mid in new_ids[:10] if mid not in ids[:10]],
            "lost_from_top10": [mid for mid in ids[:10] if mid not in new_ids[:10]],
        })
        if i % 10 == 0 or i == len(cases):
            print(f"evaluated {i}/{len(cases)}, baseline drifts={len(drifts)}", flush=True)
    return rows, drifts


def summary(rows: list[dict], method: str) -> dict:
    key = "original_rank" if method == "original" else "gated_rank"
    data = [{
        "target_id": row["target_id"], "family": row["family"],
        "lang": row["lang"], "query": row["query"], "rank": row[key],
    } for row in rows]
    metrics = score(data)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "depth-report", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    prior = args.depth_report.resolve()
    output = args.output.resolve()
    if any(not p.is_file() for p in (snapshot, prior)) or output.exists():
        parser.error("Inputs must exist; output must not exist")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must be the immutable snapshot")
    source = json.loads(prior.read_text(encoding="utf-8"))
    if (source.get("study") != "mixed-depth-recall-v1"
            or source.get("snapshot_sha256") != hash_file(snapshot)
            or source.get("expected_top5_drift_count") != 0):
        parser.error("Frozen baseline identity or parity is invalid")
    cases = list(source["queries"])
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("Positive limit required")
        cases = cases[:args.limit]
    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Live config not bound to private snapshot + Qwen text")
    start = time.monotonic()
    try:
        image = MemoEmbedder(get_shared_embedder())
        text = MemoEmbedder(get_shared_text_embedder())
        base = shadow_variant(search, weak_fuzzy_gate=False)
        gated = shadow_variant(search, weak_fuzzy_gate=True)
        for fn in (base, gated):
            fn.__globals__["_get_embedder"] = lambda: image
            fn.__globals__["_get_text_embedder"] = lambda: text
        rows, drifts = evaluate_cases(cases, base, gated)
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    groups = {}
    for family in ("text", "visual", "gif"):
        for lang in ("en", "ru"):
            subset = [r for r in rows if r["family"] == family and r["lang"] == lang]
            groups[f"{family}_{lang}"] = {
                "original": summary(subset, "original"),
                "gated": summary(subset, "gated"),
                "top10_order_changes": sum(r["changed_top10"] for r in subset),
            }
    groups["all"] = {
        "original": summary(rows, "original"),
        "gated": summary(rows, "gated"),
        "top10_order_changes": sum(r["changed_top10"] for r in rows),
    }
    result = {
        "study": "weak-fuzzy-branch-ablation-v1",
        "frozen_report_sha256": hash_file(prior),
        "snapshot_sha256": hash_file(snapshot),
        "source_replacement": {"before": BEFORE, "after": AFTER},
        "source_confidence_threshold": "0.55 already exists in search_lexical",
        "rows": rows, "groups": groups,
        "baseline_drift_count": len(drifts), "baseline_drifts": drifts,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "limitations": [
            "Single post-hoc branch ablation, not independently human-graded",
            "Weak-fuzzy guard affects all media; never deploy without negative controls",
            "Uses existing curated query/target corpus and can overfit",
            "No lexical stemming model or OCR text is changed",
        ],
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "queries": len(rows), "baseline_drifts": len(drifts),
        "summary": {
            key: {
                "old_hit1": value["original"].get("hits", {}).get("@1"),
                "new_hit1": value["gated"].get("hits", {}).get("@1"),
                "old_hit10": value["original"].get("hits", {}).get("@10"),
                "new_hit10": value["gated"].get("hits", {}).get("@10"),
                "top10_changed": value["top10_order_changes"],
            } for key, value in groups.items()
        },
    }, ensure_ascii=False))
    return 0 if not drifts else 2


if __name__ == "__main__":
    raise SystemExit(main())
