"""Query-only zero-shot gate for EmbeddingGemma sticker visual-first ordering.

Uses the existing frozen Qwen3 TEXT vs VISUAL prototypes and the earlier 0.03
margin. Not target-dependent, but this convenience corpus is not independent.
Only a cloned search function is changed; live bot and SQLite stay untouched.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path

from scripts.eval_intent_gate import compute_scores
from scripts.eval_mixed_recall_depth import score
from scripts.eval_pack_cap_ablation import MemoEmbedder
from scripts.eval_vlm_caption_shadow import hash_file

MARKER = "and max(text_best.values()) < 0.55"
INJECTION = MARKER + "\n        and not _shadow_text_intent(query)"
MARGIN = 0.03


def visual_guard_shadow(search_module):
    body = inspect.getsource(search_module.search)
    if body.count(MARKER) != 1:
        raise ValueError("Sticker visual-first source contract changed")
    namespace = dict(search_module.search.__globals__)
    exec(compile(body.replace(MARKER, INJECTION), "shadow-text-intent-guard", "exec"),
         namespace)
    return namespace[search_module.search.__name__]


def classify_query_text(cases: list[dict], text_embed_fn) -> dict[str, float]:
    """Classifier sees only English query strings, never media or target IDs."""
    queries = sorted({
        row["query"] for row in cases
        if row["lang"] == "en" and row["query"].strip()
    })
    results = compute_scores(
        [{"query": query} for query in queries], text_embed_fn
    )
    return {
        query: float(scores["text_score"] - scores["visual_score"])
        for query, scores in zip(queries, results, strict=True)
    }


def route(margins: dict[str, float], query: str) -> bool:
    # All Cyrillic/Russian queries are intentionally left in the baseline lane.
    # Do not guess with an English-only, unvalidated query-intent classifier.
    return query in margins and margins[query] > MARGIN


def run_cases(cases: list[dict], gated_fn, *, baseline_fn=None,
              verify_first: int = 5) -> tuple[list[dict], list[dict]]:
    rows, drifts = [], []
    for i, original in enumerate(cases, 1):
        expected = original["top50"]
        if baseline_fn is not None and i <= verify_first:
            got = [
                row.media_id
                for row in baseline_fn(
                    original["query"], top_k=50, media_kind=None, active_only=True
                )
            ]
            if got != expected:
                drifts.append({
                    "index": i, "query": original["query"],
                    "expected": expected[:10], "observed": got[:10],
                })
        hits = gated_fn(original["query"], top_k=50, media_kind=None, active_only=True)
        ids = [hit.media_id for hit in hits]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated candidate")
        target = original["target_id"]
        prior = original["rank"]
        current = ids.index(target) + 1 if target in ids else None
        rows.append({
            "family": original["family"], "lang": original["lang"],
            "target_id": target, "query": original["query"],
            "baseline_rank": prior, "gated_rank": current,
            "old_top10": expected[:10], "new_top10": ids[:10],
            "changed_top10": expected[:10] != ids[:10],
        })
        if i % 10 == 0 or i == len(cases):
            print(f"gated search {i}/{len(cases)}, parity drifts={len(drifts)}", flush=True)
    return rows, drifts


def summarize(rows: list[dict], label: str) -> dict:
    items = [{
        "family": row["family"], "lang": row["lang"],
        "target_id": row["target_id"], "query": row["query"],
        "rank": row[label],
    } for row in rows]
    return score(items)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "depth-report", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    snapshot, frozen, out = (
        args.snapshot.resolve(), args.depth_report.resolve(), args.output.resolve()
    )
    if not snapshot.is_file() or not frozen.is_file() or out.exists():
        parser.error("Inputs must exist; output must be new")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must explicitly refer to the private SQLite snapshot")
    data = json.loads(frozen.read_text(encoding="utf-8"))
    if data.get("study") != "mixed-depth-recall-v1" or data["snapshot_sha256"] != hash_file(snapshot):
        parser.error("Wrong frozen snapshot or baseline")
    if data["expected_top5_drift_count"]:
        parser.error("Reference baseline had drift")
    cases = data["queries"][:args.limit] if args.limit else data["queries"]
    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Application must point to snapshot and dedicated text model")
    start = time.monotonic()
    try:
        img = MemoEmbedder(get_shared_embedder())
        txt_raw = get_shared_text_embedder()
        txt = MemoEmbedder(txt_raw)
        margins = classify_query_text(cases, txt_raw.embed_texts)
        fn = visual_guard_shadow(search)
        fn.__globals__["_get_embedder"] = lambda: img
        fn.__globals__["_get_text_embedder"] = lambda: txt
        fn.__globals__["_shadow_text_intent"] = lambda query: route(margins, query)
        rows, drifts = run_cases(
            cases, fn, baseline_fn=search.search, verify_first=5
        )
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    groups = {}
    for family in ("text", "visual", "gif"):
        for lang in ("en", "ru"):
            subset = [r for r in rows if r["family"] == family and r["lang"] == lang]
            groups[f"{family}_{lang}"] = {
                "original": summarize(subset, "baseline_rank"),
                "gated": summarize(subset, "gated_rank"),
                "changed_top10": sum(r["changed_top10"] for r in subset),
                "text_intent": sum(route(margins, r["query"]) for r in subset),
            }
    groups["all"] = {
        "original": summarize(rows, "baseline_rank"),
        "gated": summarize(rows, "gated_rank"),
        "changed_top10": sum(r["changed_top10"] for r in rows),
        "text_intent": sum(route(margins, r["query"]) for r in rows),
    }
    result = {
        "study": "visual-first-zero-shot-intent-guard-v1",
        "snapshot_sha256": hash_file(snapshot),
        "frozen_depth_sha256": hash_file(frozen),
        "margin": MARGIN,
        "query_margins": margins,
        "source_replacement": {"before": MARKER, "after": INJECTION},
        "baseline_parity_checked": min(5, len(cases)),
        "baseline_parity_drifts": drifts,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "groups": groups, "rows": rows,
        "limitations": [
            "User queries and target relevance are assistant-authored, not independent",
            "Text-intent prototypes were selected in an earlier experiment on overlapping cases",
            "A route based on the user's entire query can misclassify meme captions",
            "Only an in-memory shadow clone of search modified; no production changes",
            "Russian queries left unchanged to minimize unvalidated cross-lingual routing",
        ],
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "baseline_parity_drifts": len(drifts), "groups": {
            name: {
                "old_top1": group["original"].get("hits", {}).get("@1"),
                "new_top1": group["gated"].get("hits", {}).get("@1"),
                "old_top10": group["original"].get("hits", {}).get("@10"),
                "new_top10": group["gated"].get("hits", {}).get("@10"),
                "changed": group["changed_top10"], "routed": group["text_intent"],
            } for name, group in groups.items()
        },
    }, ensure_ascii=False))
    return 0 if not drifts else 2


if __name__ == "__main__":
    raise SystemExit(main())
