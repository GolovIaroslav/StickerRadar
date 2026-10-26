"""Offline EN->RU query-expansion retrieval benchmark.

Requires a prepared private query translation file (no external APIs used).
Search results are generated solely against a configured SQLite snapshot.
Translation variants were registered before looking at retrieval rankings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from scripts.ablate_search_fusion import CachedEncoder, metrics, target_rank


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def active_media_ids(conn: sqlite3.Connection, media_kind: str) -> set[int]:
    """Mirror bot active-only membership for scoped and default mixed searches."""
    if media_kind not in ("sticker", "gif", "mixed"):
        raise ValueError("Unsupported evaluation media kind")
    stickers = ("media_kind='sticker' AND "
                "(is_installed=1 OR is_favorite=1 OR is_recent=1)")
    gifs = "media_kind='gif' AND is_saved_gif=1"
    predicate = {
        "sticker": stickers,
        "gif": gifs,
        "mixed": f"({stickers}) OR ({gifs})",
    }[media_kind]
    return {int(row[0]) for row in conn.execute(
        "SELECT id FROM media_items WHERE " + predicate
    )}


def merge_ranked(
    original: list[Any],
    translated: list[Any],
    *,
    translated_weight: float,
    top_k: int = 50,
    cap_per_pack: int = 3,
    rrf_k: int = 60,
) -> list[Any]:
    """Rank-based fusion; apply a single pack cap after combining two lists."""
    if translated_weight <= 0 or cap_per_pack < 1 or top_k < 1 or rrf_k < 1:
        raise ValueError("Invalid fusion parameters")
    scores: dict[int, float] = {}
    info: dict[int, Any] = {}
    first_seen: dict[int, int] = {}
    for weight, ranked in ((1.0, original), (translated_weight, translated)):
        for rank, hit in enumerate(ranked, start=1):
            mid = hit.media_id
            scores[mid] = scores.get(mid, 0.0) + weight / (rrf_k + rank)
            if mid not in info:
                info[mid] = hit
                first_seen[mid] = len(first_seen)
    packs: dict[str, int] = {}
    result: list[Any] = []
    for mid in sorted(scores, key=lambda mid: (-scores[mid], first_seen[mid])):
        hit = info[mid]
        pack = hit.set_short_name or f"__single_{mid}"
        if packs.get(pack, 0) >= cap_per_pack:
            continue
        packs[pack] = packs.get(pack, 0) + 1
        result.append(hit)
        if len(result) >= top_k:
            break
    return result


def summarize(cases: list[dict], names: tuple[str, ...]) -> dict:
    stats: dict[str, dict] = {}
    for name in names:
        ranks = [case["ranks"][name] for case in cases]
        changed = [
            {"id": case["id"], "baseline": case["ranks"]["original"],
             "new": case["ranks"][name]}
            for case in cases if case["ranks"][name] != case["ranks"]["original"]
        ]
        stats[name] = {
            **metrics(ranks),
            "changed_ranks": len(changed),
            "new_top10_hits": sum(
                (change["baseline"] is None or change["baseline"] > 10)
                and change["new"] is not None and change["new"] <= 10
                for change in changed
            ),
            "lost_top10_hits": sum(
                change["baseline"] is not None and change["baseline"] <= 10
                and (change["new"] is None or change["new"] > 10)
                for change in changed
            ),
            "changes": changed,
        }
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("db-snapshot", "corpus", "translations", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--media-kind", choices=("sticker", "gif", "mixed"), default="sticker")
    parser.add_argument("--active-only", action="store_true")
    args = parser.parse_args()
    paths = [args.db_snapshot.resolve(), args.corpus.resolve(),
             args.translations.resolve()]
    snapshot, corpus_file, translations_file = paths
    reference_file = args.reference.resolve() if args.reference else None
    if reference_file is not None:
        paths.append(reference_file)
    output = args.output.resolve()
    if any(not p.is_file() for p in paths):
        parser.error("Snapshot, corpus, translations, reference must exist")
    if output.exists() or output in paths:
        parser.error("Output must be a new, separate file")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must point explicitly to the private snapshot")
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            parser.error("Snapshot failed integrity check")
        media_count = conn.execute("SELECT count(*) FROM media_items").fetchone()[0]
        active_ids = None
        if args.active_only:
            active_ids = active_media_ids(conn, args.media_kind)

    corpus = json.loads(corpus_file.read_text(encoding="utf-8"))
    translations = json.loads(translations_file.read_text(encoding="utf-8"))
    translated_rows = translations["rows"]
    if not corpus or len(translated_rows) != len(corpus):
        parser.error("Empty or mismatched evaluation input size")
    if len({row["id"] for row in corpus}) != len(corpus):
        parser.error("Duplicate labeled IDs")
    if [(c["id"], c["en"]) for c in corpus] != [
        (t["id"], t["en_query"]) for t in translated_rows
    ]:
        parser.error("Translation corpus identity/order mismatch")
    if not all(t["ru_translation"].strip() for t in translated_rows):
        parser.error("Empty translated query")
    original_count = len(corpus)
    if active_ids is not None:
        retained = [(row, trans) for row, trans in zip(corpus, translated_rows)
                    if row["id"] in active_ids]
        if not retained:
            parser.error("No currently active labeled media")
        corpus = [pair[0] for pair in retained]
        translated_rows = [pair[1] for pair in retained]

    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Application config not using snapshot and local Qwen branch")
    image = CachedEncoder(get_shared_embedder())
    text = CachedEncoder(get_shared_text_embedder())
    search._get_embedder = lambda: image
    search._get_text_embedder = lambda: text

    names = ("original", "translated", "rrf_translated_050", "rrf_translated_100")
    search_kind = None if args.media_kind == "mixed" else args.media_kind
    result_rows: list[dict] = []
    times: list[float] = []
    started = time.perf_counter()
    try:
        for case, translation in zip(corpus, translated_rows):
            query = case["en"]
            translated_query = translation["ru_translation"]
            begin = time.perf_counter()
            original = search.search(query, top_k=100, media_kind=search_kind,
                                     active_only=args.active_only)
            translated = search.search(
                translated_query, top_k=100, media_kind=search_kind,
                active_only=args.active_only
            )
            results = {
                "original": original[:50],
                "translated": translated[:50],
                "rrf_translated_050": merge_ranked(
                    original, translated, translated_weight=0.5
                ),
                "rrf_translated_100": merge_ranked(
                    original, translated, translated_weight=1.0
                ),
            }
            times.append(time.perf_counter() - begin)
            result_rows.append({
                "id": case["id"], "en_query": query,
                "ru_translation": translated_query,
                "ranks": {name: target_rank(hits, case["id"])
                          for name, hits in results.items()},
                "top5": {name: [hit.media_id for hit in hits[:5]]
                         for name, hits in results.items()},
            })
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()

    mismatches = []
    if reference_file is not None:
        previous = json.loads(reference_file.read_text(encoding="utf-8"))
        expected = {
            row["id"]: row["rank_after"] for row in previous["results"]
            if row["language"] == "en"
        }
        actual = {row["id"]: row["ranks"]["original"] for row in result_rows}
        mismatches = [
            {"id": mid, "expected": expected.get(mid), "actual": actual.get(mid)}
            for mid in sorted(set(expected) | set(actual))
            if mid not in expected or mid not in actual
            or expected[mid] != actual[mid]
        ]
    report = {
        "study": "en-to-ru-query-translation-expansion-v1",
        "mode": f"offline-{args.media_kind}-English-{len(corpus)}-queries",
        "active_only": args.active_only,
        "excluded_inactive_labeled_cases": original_count - len(corpus),
        "baseline_matches_saved_ranks": None if reference_file is None
                                        else not mismatches,
        "baseline_mismatches": mismatches,
        "snapshot_media": media_count,
        "snapshot_sha256": digest(snapshot),
        "corpus_sha256": digest(corpus_file),
        "translation_sha256": digest(translations_file),
        "translation_model": translations["model"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "query_latency_warm_pairs_seconds": {
            "min": round(min(times), 3),
            "mean": round(sum(times) / len(times), 3),
            "max": round(max(times), 3),
        },
        "model_embedding_calls": {"image": image.misses, "text": text.misses},
        "summary": summarize(result_rows, names),
        "queries": result_rows,
        "limitations": [
            "Small curated, nonindependent corpus; no human-held-out negatives",
            "English queries only; no bidirectional RU->EN model tested",
            "Each language search already has per-pack cap and top100 truncation",
            "Result fusion uses only ranks, not calibrated modality scores",
            "Model inference latency and search are not separately timed",
            "Production search and working SQLite unchanged",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "baseline_parity": report["baseline_matches_saved_ranks"],
        "mismatches": mismatches,
        "summary": {name: {
            k: v for k, v in s.items() if k not in ("changes",)
        } for name, s in report["summary"].items()},
        "focus": [
            {"id": case["id"], "ranks": case["ranks"], "ru": case["ru_translation"]}
            for case in result_rows if case["id"] in (681, 871, 3127)
        ],
        "embedding_calls": report["model_embedding_calls"],
        "elapsed_seconds": report["elapsed_seconds"],
        "output": str(output),
    }, indent=2, ensure_ascii=False))
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
