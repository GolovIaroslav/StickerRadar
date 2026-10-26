"""Frozen depth audit of the existing mixed RU/EN sticker/GIF search, top 50.

One user-supplied target per assistant-curated query: these are positive-target
coverage numbers, not unbiased population recall or human relevance judgements.
No model change, no query expansion, no SQLite mutation, no oracle insertion.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file

DEPTHS = (1, 5, 10, 30, 50)


def build_cases(manifest: dict, text: list[dict], active_ids: set[int]) -> tuple[list[dict], list[int]]:
    """Keep the earlier frozen 40 queries, plus only currently active text targets."""
    if manifest.get("study") != "frozen-mixed-top5-caption-rerank-v1":
        raise ValueError("Unexpected query manifest")
    cases = []
    for case in manifest["queries"]:
        if int(case["target_id"]) not in active_ids:
            raise ValueError(f"Previously frozen target became inactive: {case['target_id']}")
        cases.append({
            "family": case["family"], "lang": case["lang"], "target_id": case["target_id"],
            "query": case["query"], "expected_top5": case["baseline_ids"],
        })
    if len(cases) != 40:
        raise ValueError("Expected 40 frozen visual/GIF queries")
    excluded = []
    seen = set()
    for row in text:
        mid = int(row["id"])
        if mid in seen:
            raise ValueError("Duplicate text target")
        seen.add(mid)
        if mid not in active_ids:
            excluded.append(mid)
            continue
        for lang in ("en", "ru"):
            cases.append({
                "family": "text", "lang": lang, "target_id": mid,
                "query": row[lang], "expected_top5": None,
            })
    if len({(row["family"], row["lang"], row["target_id"]) for row in cases}) != len(cases):
        raise ValueError("Duplicate query identity")
    if any(not row["query"].strip() for row in cases):
        raise ValueError("Empty query")
    return cases, excluded


def find_rank(ids: list[int], mid: int) -> int | None:
    return ids.index(mid) + 1 if mid in ids else None


def score(rows: list[dict]) -> dict:
    count = len(rows)
    if count == 0:
        return {"queries": 0}
    ranks = [row["rank"] for row in rows]
    return {
        "queries": count,
        "hits": {f"@{k}": sum(rank is not None and rank <= k for rank in ranks)
                 for k in DEPTHS},
        "mrr@50": round(sum(1.0 / rank for rank in ranks if rank is not None) / count, 6),
        "missed@50": [
            {"target_id": row["target_id"], "query": row["query"], "family": row["family"],
             "lang": row["lang"]}
            for row in rows if row["rank"] is None
        ],
    }


def audit(cases: list[dict], search_fn, *, saved_text_en: dict[int, list[int]]) -> tuple[list[dict], list[dict]]:
    records, drifts = [], []
    for i, case in enumerate(cases, 1):
        call_start = time.monotonic()
        hits = search_fn(case["query"], top_k=50, media_kind=None, active_only=True)
        latency = time.monotonic() - call_start
        ids = [h.media_id for h in hits]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate search IDs in {case['family']}/{case['target_id']}")
        expected = case["expected_top5"]
        if expected is None and case["family"] == "text" and case["lang"] == "en":
            expected = saved_text_en.get(case["target_id"])
        if expected is not None and ids[:len(expected)] != expected:
            drifts.append({
                "family": case["family"], "lang": case["lang"],
                "target_id": case["target_id"],
                "expected": expected, "actual": ids[:len(expected)],
            })
        records.append({
            **{k: case[k] for k in ("family", "lang", "query", "target_id")},
            "rank": find_rank(ids, case["target_id"]),
            "top50": ids, "latency_seconds": round(latency, 5),
        })
        if i % 10 == 0 or i == len(cases):
            print(f"searched {i}/{len(cases)}, drifts={len(drifts)}", flush=True)
    return records, drifts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("db-snapshot", "manifest", "text-corpus", "saved-text-en", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    db, manifest, text_path, saved, output = [
        getattr(args, key).resolve()
        for key in ("db_snapshot", "manifest", "text_corpus", "saved_text_en", "output")
    ]
    if any(not p.is_file() for p in (db, manifest, text_path, saved)) or output.exists():
        parser.error("All inputs must exist and output must be fresh")
    if Path(os.environ.get("DB_PATH", "")).resolve() != db:
        parser.error("DB_PATH must reference the intended private SQLite snapshot")
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as connection:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            parser.error("Snapshot failed integrity check")
        active_ids = {
            int(x[0]) for x in connection.execute(
                """SELECT id FROM media_items WHERE
                   (media_kind='sticker' AND
                    (is_installed=1 OR is_favorite=1 OR is_recent=1))
                   OR (media_kind='gif' AND is_saved_gif=1)"""
            )
        }
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    if frozen.get("snapshot_sha256") != hash_file(db):
        parser.error("Frozen manifest snapshot hash disagrees")
    cases, excluded = build_cases(
        frozen, json.loads(text_path.read_text(encoding="utf-8")), active_ids
    )
    saved_data = json.loads(saved.read_text(encoding="utf-8"))
    if (saved_data.get("snapshot_sha256") != hash_file(db)
            or not saved_data.get("active_only")
            or not saved_data.get("mode", "").startswith("offline-mixed")):
        parser.error("Prior EN text baseline must match mixed active-only SQLite snapshot")
    reference = {
        int(row["id"]): row["top5"]["original"] for row in saved_data["queries"]
    }
    from app import config, search
    from app import db as db_module
    from app.embeddings import unload_shared_embedder
    from app.text_embed import unload_shared_text_embedder
    if config.DB_PATH.resolve() != db or not config.TEXT_EMBED_ENABLED:
        parser.error("Application config must use the snapshot and text encoder")
    start = time.monotonic()
    try:
        rows, drifts = audit(cases, search.search, saved_text_en=reference)
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db_module.close()
    by_family = {}
    for family in ("text", "visual", "gif"):
        for lang in ("en", "ru"):
            key = f"{family}_{lang}"
            by_family[key] = score([row for row in rows
                                    if row["family"] == family and row["lang"] == lang])
    by_family["all"] = score(rows)
    report = {
        "study": "mixed-depth-recall-v1",
        "snapshot_sha256": hash_file(db),
        "manifest_sha256": hash_file(manifest),
        "text_corpus_sha256": hash_file(text_path),
        "prior_en_sha256": hash_file(saved),
        "excluded_inactive_text_ids": excluded,
        "expected_top5_drift_count": len(drifts),
        "expected_top5_drifts": drifts,
        "search_scope": "media_kind=None active_only=True",
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "metrics": by_family, "queries": rows,
        "limitations": [
            "Assistant-authored one-positive-per-query labels; not representative of population",
            "Dataset mixes different manually curated target sets and media types",
            "Missing rank@50 may be a rank/candidate failure, or incorrect human relevance assumption",
            "No graded multi-positive judgments: precision/FPR/nDCG not measurable",
            "Search top_k=50 can differ from top_k=5; any drift is reported explicitly",
        ],
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("FINAL", json.dumps({
        "rows": len(rows), "excluded": excluded,
        "top5_drifts": len(drifts),
        "summary": by_family,
        "elapsed_seconds": report["elapsed_seconds"], "output": str(output),
    }, ensure_ascii=False))
    return 0 if not drifts else 2


if __name__ == "__main__":
    raise SystemExit(main())
