"""Freeze a query-blind mixed-media top-five candidate pool for caption reranking.

Query/target labels are assistant-authored and predate caption generation.
Targets never get injected into the candidate pool. No production DB writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import time
from pathlib import Path

SEED = 20261026


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_cases(visual: list[dict], gifs: list[dict]) -> list[dict]:
    """Select all 12 visual queries and 8 GIF queries before seeing caption output."""
    if len(visual) != 12 or len(gifs) != 36:
        raise ValueError("Unexpected frozen corpus size")
    chosen_gifs = random.Random(SEED).sample(gifs, 8)
    cases = [
        {"family": family, "target_id": int(row["id"]),
         "en": row["en"], "ru": row["ru"]}
        for family, subset in (("visual", visual), ("gif", chosen_gifs))
        for row in subset
    ]
    if len({(row["family"], row["target_id"]) for row in cases}) != 20:
        raise ValueError("Duplicate labels")
    if any(not row["en"].strip() or not row["ru"].strip() for row in cases):
        raise ValueError("Empty query")
    return cases


def freeze(
    cases: list[dict],
    search_fn,
    en_reference: dict[str, dict[int, list[int]]],
) -> tuple[list[dict], list[int]]:
    queries = []
    candidates = set()
    for case in cases:
        for lang in ("en", "ru"):
            results = search_fn(case[lang], top_k=5, media_kind=None, active_only=True)
            ids = [hit.media_id for hit in results]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate IDs in ranked search results")
            if lang == "en" and ids != en_reference[case["family"]][case["target_id"]]:
                raise ValueError(f"Saved baseline top5 drift: {case['family']} {case['target_id']}")
            candidates.update(ids)
            queries.append({
                "family": case["family"], "target_id": case["target_id"],
                "lang": lang, "query": case[lang], "baseline_ids": ids,
                "baseline_target_rank": (
                    ids.index(case["target_id"]) + 1 if case["target_id"] in ids else None
                ),
            })
    return queries, sorted(candidates)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("db-snapshot", "visual-corpus", "gif-corpus",
                  "saved-visual", "saved-gif", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    files = {key: getattr(args, key.replace("-", "_")).resolve()
             for key in ("db-snapshot", "visual-corpus", "gif-corpus",
                         "saved-visual", "saved-gif", "output")}
    output = files["output"]
    if output.exists() or any(
        not val.is_file() for name, val in files.items() if name != "output"
    ):
        parser.error("All inputs must exist; output must be new")
    snapshot = files["db-snapshot"]
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must be an explicit immutable SQLite snapshot")

    visual = json.loads(files["visual-corpus"].read_text(encoding="utf-8"))
    gifs = json.loads(files["gif-corpus"].read_text(encoding="utf-8"))
    cases = select_cases(visual, gifs)
    saved = {
        key: json.loads(files[name].read_text(encoding="utf-8"))
        for key, name in (("visual", "saved-visual"), ("gif", "saved-gif"))
    }
    identity = sha(snapshot)
    for key, report in saved.items():
        if not report["active_only"] or not report["mode"].startswith("offline-mixed"):
            parser.error(f"{key} reference not mixed active-only")
        if report["snapshot_sha256"] != identity:
            parser.error(f"{key} reference used a different snapshot")
    en_reference = {
        key: {int(row["id"]): row["top5"]["original"]
              for row in data["queries"]}
        for key, data in saved.items()
    }
    from app import config, db, search
    from app.embeddings import unload_shared_embedder
    from app.text_embed import unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Application configuration does not use snapshot + text branch")

    start = time.monotonic()
    try:
        queries, candidate_ids = freeze(cases, search.search, en_reference)
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            parser.error("Snapshot integrity failure")
        candidates = {}
        for mid in candidate_ids:
            row = conn.execute(
                "SELECT id, media_kind, sticker_format, local_path "
                "FROM media_items WHERE id=?", (mid,)
            ).fetchone()
            if row is None:
                parser.error("Candidate missing from snapshot")
            candidates[str(mid)] = {
                "media_kind": row[1], "sticker_format": row[2],
                "local_path": row[3],
            }
    counts = {family: {
        lang: {
            "query_count": sum(q["family"] == family and q["lang"] == lang for q in queries),
            "found_at_1": sum(q["family"] == family and q["lang"] == lang
                              and q["baseline_target_rank"] == 1 for q in queries),
            "found_at_5": sum(q["family"] == family and q["lang"] == lang
                              and q["baseline_target_rank"] is not None for q in queries),
        } for lang in ("en", "ru")} for family in ("visual", "gif")}
    report = {
        "study": "frozen-mixed-top5-caption-rerank-v1",
        "seed": SEED, "snapshot_sha256": identity,
        "corpus_sha256": {key: sha(files[key]) for key in ("visual-corpus", "gif-corpus")},
        "saved_reference_sha256": {
            key: sha(files[key]) for key in ("saved-visual", "saved-gif")
        },
        "selection": "12 frozen visual cases + 8 GIF cases seed-random; 2 languages each",
        "candidate_selection": "all and only original production top5, no target insertion",
        "candidate_count": len(candidate_ids),
        "counts": counts, "elapsed_seconds": round(time.monotonic() - start, 3),
        "queries": queries, "candidates": candidates,
        "limitations": [
            "Small assistant-curated labels, not independent human relevance judgements",
            "Only reranks production top5; cannot recover targets outside baseline top5",
            "Selecting candidates by baseline retrieval introduces rank-conditioned sampling",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({"queries": len(queries), "candidates": len(candidates),
                      "counts": counts, "elapsed": report["elapsed_seconds"],
                      "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
