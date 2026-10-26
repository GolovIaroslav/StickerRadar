"""Shadow A/B: preserve original first-page results and add local Qwen text rescue.

Only applies to EN requests classified TEXT by frozen zero-shot prototype margin,
with a sticker (not GIF) as original top1. Does not use target IDs for routing.
The original retrieval result is immutable; all operations on local snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from scripts.eval_intent_gate import compute_scores
from scripts.eval_mixed_recall_depth import score
from scripts.eval_translation_expansion import merge_ranked
from scripts.eval_vlm_caption_shadow import hash_file

WEIGHTS = (.25, .5, 1.0)
MARGIN = .03


def rescue_tail(original: list, text: list, *,
                fixed_first: int = 10, text_quota: int = 30,
                top_k: int = 50, pack_cap: int = 3) -> list:
    """Keep the entire original first page and its order, then interleave a text tail."""
    if len({hit.media_id for hit in original}) != len(original):
        raise ValueError("Duplicate original results")
    if not 0 < fixed_first <= top_k or text_quota < 0 or pack_cap < 1:
        raise ValueError("Invalid rescue parameters")
    if len(original) < fixed_first:
        # Do not silently manufacture extra first-page content.
        return list(original)
    results = list(original[:fixed_first])
    present = {hit.media_id for hit in results}
    counts: dict[str, int] = {}
    def key(hit):
        return hit.set_short_name or f"__single_{hit.media_id}"
    for hit in results:
        name = key(hit)
        counts[name] = counts.get(name, 0) + 1
    def add(hit):
        if hit.media_id in present:
            return
        name = key(hit)
        if counts.get(name, 0) >= pack_cap:
            return
        present.add(hit.media_id)
        counts[name] = counts.get(name, 0) + 1
        results.append(hit)
    for hit in text[:text_quota]:
        if len(results) >= top_k:
            break
        add(hit)
    for hit in original[fixed_first:]:
        if len(results) >= top_k:
            break
        add(hit)
    if [x.media_id for x in results[:fixed_first]] != [
        x.media_id for x in original[:fixed_first]
    ]:
        raise AssertionError("Original first page changed")
    return results


def eligible(query: dict, margin: dict[str, float], kinds: dict[int, str]) -> bool:
    ids = query["top50"]
    return bool(ids) and query["lang"] == "en" and margin.get(
        query["query"], -1
    ) > MARGIN and kinds[ids[0]] == "sticker"


def compare(cases: list[dict], margin: dict[str, float], kind: dict[int, str],
            pack: dict[int, str | None], text_search) -> list[dict]:
    rows = []
    for i, case in enumerate(cases, 1):
        old_ids = case["top50"]
        original = [
            SimpleNamespace(media_id=mid, set_short_name=pack.get(mid))
            for mid in old_ids
        ]
        routed = eligible(case, margin, kind)
        results = {"original": original}
        text_only_seconds = 0.0
        if routed:
            text_start = time.monotonic()
            text_hits = text_search(case["query"], top_k=100,
                                    media_kind=None, active_only=True)
            text_only_seconds = time.monotonic() - text_start
            for weight in WEIGHTS:
                results[f"rrf_{weight:g}"] = merge_ranked(
                    original, text_hits, translated_weight=weight, top_k=50,
                )
            results["tail_10_30"] = rescue_tail(original, text_hits)
        else:
            for weight in WEIGHTS:
                results[f"rrf_{weight:g}"] = original
            results["tail_10_30"] = original
        target = case["target_id"]
        row = {
            "family": case["family"], "lang": case["lang"],
            "query": case["query"], "target_id": target, "routed": routed,
            "baseline_target_rank": case["rank"],
            "text_only_seconds": round(text_only_seconds, 4),
            "modes": {},
        }
        for mode, hits in results.items():
            ids = [hit.media_id for hit in hits]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate candidate after fusion")
            rank = ids.index(target) + 1 if target in ids else None
            def pack_key(mid):
                return pack.get(mid) or f"__single_{mid}"
            row["modes"][mode] = {
                "rank": rank, "top10": ids[:10], "top50": ids[:50],
                "count": len(ids),
                "unique_packs_top30": len({pack_key(mid) for mid in ids[:30]}),
                "overlap_baseline_top50": len(set(ids[:50]) & set(old_ids[:50])),
            }
        if row["modes"]["original"]["rank"] != case["rank"]:
            raise ValueError("Saved original rank differs from frozen baseline")
        if row["modes"]["tail_10_30"]["top10"] != old_ids[:10]:
            raise ValueError("Rescue changed first 10 positions")
        rows.append(row)
        if i % 15 == 0 or i == len(cases):
            print(f"tail rescue evaluated {i}/{len(cases)}", flush=True)
    return rows


def summarize(cases: list[dict], method: str) -> dict:
    return score([{
        "target_id": x["target_id"], "query": x["query"],
        "family": x["family"], "lang": x["lang"],
        "rank": x["modes"][method]["rank"],
    } for x in cases])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "depth-report", "output"):
        p.add_argument("--"+flag, type=Path, required=True)
    a = p.parse_args()
    snapshot, frozen, out = (a.snapshot.resolve(), a.depth_report.resolve(), a.output.resolve())
    if not snapshot.is_file() or not frozen.is_file() or out.exists():
        p.error("Required files missing or output exists")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        p.error("Must set DB_PATH to the private snapshot")
    data = json.loads(frozen.read_text(encoding="utf-8"))
    if data.get("study") != "mixed-depth-recall-v1" or data["snapshot_sha256"] != hash_file(snapshot):
        p.error("Frozen baseline mismatch")
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            p.error("Corrupt snapshot")
        kinds = {}
        packs = {}
        for mid, kind, pack in conn.execute("SELECT id,media_kind,set_short_name FROM media_items"):
            kinds[mid] = kind
            packs[mid] = pack
    from app import config, db, search
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        p.error("Wrong model/config for private evaluation")
    started = time.monotonic()
    try:
        model = get_shared_text_embedder()
        english = sorted({x["query"] for x in data["queries"] if x["lang"] == "en"})
        values = compute_scores(
            [{"query": x} for x in english], model.embed_texts
        )
        margin = {
            query: float(v["text_score"] - v["visual_score"])
            for query, v in zip(english, values, strict=True)
        }
        rows = compare(
            data["queries"], margin, kinds, packs, search._search_without_image_model
        )
    finally:
        unload_shared_text_embedder()
        db.close()
    methods = ["original", *(f"rrf_{w:g}" for w in WEIGHTS), "tail_10_30"]
    groups = {}
    for family in ("text", "visual", "gif"):
        for lang in ("en", "ru"):
            cases = [x for x in rows if x["family"] == family and x["lang"] == lang]
            groups[f"{family}_{lang}"] = {
                method: summarize(cases, method) for method in methods
            }
    groups["all"] = {method: summarize(rows, method) for method in methods}
    report = {
        "study": "text-retrieval-tail-rescue-v1",
        "baseline_sha256": hash_file(frozen),
        "snapshot_sha256": hash_file(snapshot),
        "route": "zero-shot text prototype margin > .03, EN only, baseline first result sticker",
        "weights": WEIGHTS, "tail": {"fixed_first": 10, "text_quota": 30},
        "routed_queries": sum(x["routed"] for x in rows),
        "groups": groups, "rows": rows,
        "elapsed_seconds": round(time.monotonic()-started,3),
        "limitations": [
            "Post-hoc idea on assistant-labeled cases; not independent human validation",
            "Tail policy preserves top10 by design, not proven relevance improvement",
            "Additional Qwen text search adds latency; no live bot changes",
            "Original baseline top50, text-only may return a different candidate pool",
        ],
    }
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"routed":report["routed_queries"],"groups":{
        group:{mode:{
            "hit1":m["hits"]["@1"],"hit10":m["hits"]["@10"],
            "hit50":m["hits"]["@50"],"mrr":m["mrr@50"],
        } for mode,m in vals.items()} for group,vals in groups.items()
    }},ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
