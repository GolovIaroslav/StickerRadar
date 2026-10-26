"""Offline fusion ablation on a private SQLite snapshot; never edit production DB.

The alternative search functions are compiled in memory from the exact live
search function. Embedding/fuzzy caches reduce duplicated computation only.
The frozen 20-item corpus is exploratory, not independent ground truth.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import resource
import textwrap
import time
from functools import lru_cache
from pathlib import Path
from typing import Any


def make_variant(search_module: Any, fuzzy_weight: float | None):
    """Only replace the linear-fusion branch with RRF; optionally rank fuzzy OCR."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(search_module.search)))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    matches = [(i, n) for i, n in enumerate(fn.body) if isinstance(n, ast.If)
               and isinstance(n.test, ast.Name) and n.test.id == "ocr_lexical"]
    if len(matches) != 1:
        raise RuntimeError("Search implementation changed: expected one 'if ocr_lexical'")
    index, node = matches[0]
    node.test = ast.Constant(value=False)
    if fuzzy_weight is not None:
        if fuzzy_weight not in (0.25, 1.0):
            raise ValueError("Unregistered fusion experiment weight")
        insert = ast.parse(
            "if ocr_lexical:\n"
            "    lexical_lists.append((sorted(ocr_lexical, key=ocr_lexical.get, reverse=True), "
            f"{fuzzy_weight!r}))\n"
        ).body[0]
        fn.body.insert(index, insert)
    namespace = vars(search_module).copy()
    exec(compile(ast.fix_missing_locations(tree), "<ablation-only>", "exec"), namespace)
    return namespace["search"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metrics(ranks: list[int | None]) -> dict:
    n = len(ranks)
    if not n:
        raise ValueError("Empty evaluation")
    return {
        **{f"hit@{k}": sum(r is not None and r <= k for r in ranks)
           for k in (1, 5, 10, 30, 50)},
        "mrr@50": round(sum(1 / r for r in ranks if r) / n, 5),
        "single_positive_ndcg@50": round(
            sum(1 / math.log2(1 + r) for r in ranks if r) / n, 5),
    }


class CachedEncoder:
    def __init__(self, encoder):
        self.encoder = encoder
        self.cache = {}
        self.misses = 0

    def __getattr__(self, name):
        return getattr(self.encoder, name)

    def embed_text(self, text: str, **kwargs):
        key = (text, tuple(sorted(kwargs.items())))
        if key not in self.cache:
            self.cache[key] = self.encoder.embed_text(text, **kwargs)
            self.misses += 1
        return self.cache[key]


def target_rank(results: list, media_id: int) -> int | None:
    return next((i for i, hit in enumerate(results, 1) if hit.media_id == media_id), None)


def evaluate_summary(rows: list[dict], variant_names: tuple[str, ...]) -> dict:
    summary = {}
    for name in variant_names:
        counts = {
            language: metrics([r["ranks"][name] for r in rows
                               if language == "all" or r["language"] == language])
            for language in ("ru", "en", "all")
        }
        changes = [
            {"id": r["id"], "language": r["language"],
             "before": r["ranks"]["production"], "after": r["ranks"][name]}
            for r in rows if r["ranks"]["production"] != r["ranks"][name]
        ]
        counts["changed_ranks"] = len(changes)
        counts["new_top10_hits"] = sum(
            (r["before"] is None or r["before"] > 10)
            and (r["after"] is not None and r["after"] <= 10) for r in changes)
        counts["lost_top10_hits"] = sum(
            (r["before"] is not None and r["before"] <= 10)
            and (r["after"] is None or r["after"] > 10) for r in changes)
        counts["changes"] = changes
        summary[name] = counts
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("db-snapshot", "corpus", "reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    snapshot = args.db_snapshot.resolve()
    output = args.output.resolve()
    if not all(p.is_file() for p in (snapshot, args.corpus, args.reference)):
        parser.error("Snapshot, corpus and saved reference must exist")
    if output.exists() or output == snapshot:
        parser.error("Refusing to overwrite experiment output or snapshot")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must explicitly point to the private snapshot")

    import sqlite3
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        assert conn.execute("pragma integrity_check").fetchone()[0] == "ok"
        media_count = conn.execute("select count(*) from media_items").fetchone()[0]

    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Expected snapshot DB and enabled Qwen text encoder")

    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    if len(corpus) != 20 or len({case["id"] for case in corpus}) != 20:
        parser.error("Unexpected frozen corpus shape")
    image = CachedEncoder(get_shared_embedder())
    text = CachedEncoder(get_shared_text_embedder())
    search._get_embedder = lambda: image
    search._get_text_embedder = lambda: text
    search.ocr_text_match_score = lru_cache(maxsize=250000)(search.ocr_text_match_score)

    variants = {
        "production": search.search,
        "rrf_without_fuzzy": make_variant(search, None),
        "rrf_fuzzy_025": make_variant(search, 0.25),
        "rrf_fuzzy_100": make_variant(search, 1.0),
    }
    started = time.monotonic()
    rows = []
    try:
        for case in corpus:
            for lang in ("ru", "en"):
                hits = {name: fn(case[lang], 50, media_kind="sticker", active_only=False)
                        for name, fn in variants.items()}
                rows.append({
                    "id": case["id"], "language": lang, "query": case[lang],
                    "ranks": {name: target_rank(h, case["id"]) for name, h in hits.items()},
                    "top5": {name: [r.media_id for r in h[:5]] for name, h in hits.items()},
                })
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    saved = json.loads(args.reference.read_text(encoding="utf-8"))
    expected = {(r["id"], r["language"]): r["rank_after"] for r in saved["results"]}
    actual = {(r["id"], r["language"]): r["ranks"]["production"] for r in rows}
    mismatches = [
        {"id": key[0], "lang": key[1], "expected": expected.get(key),
         "actual": actual.get(key)}
        for key in sorted(set(expected) | set(actual))
        if key not in expected or key not in actual or expected[key] != actual[key]
    ]
    report = {
        "study": "20261026-fusion-ablation-v1",
        "retrieval_mode": "sticker_unfiltered_saved_reference",
        "source": "isolated_branch_ca2dea3_plus_ablation_script",
        "snapshot_media": media_count,
        "snapshot_sha256": sha(snapshot),
        "corpus_sha256": sha(args.corpus),
        "search_sha256": sha(Path(inspect.getfile(search))),
        "baseline_parity": len(mismatches) == 0,
        "baseline_mismatches": mismatches,
        "encoder_query_calls": {"image": image.misses, "text": text.misses},
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "summary": evaluate_summary(rows, tuple(variants)),
        "queries": rows,
        "limitations": [
            "Exploratory, assistant-curated 20 stickers / 40 queries; not independent labels.",
            "Only one target labeled for each query: cannot measure false positives or full nDCG.",
            "Only fusion branch differs; models, candidates, boosts and pack cap are identical.",
            "Shared warm caches invalidate per-variant latency comparisons.",
            "Production SQLite and live service are not touched.",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline_parity": report["baseline_parity"],
        "baseline_mismatches": mismatches[:10],
        "summary": {name: {lang: info[lang] for lang in ("ru", "en", "all")}
                    for name, info in report["summary"].items()},
        "changed": {name: [info["changed_ranks"], info["new_top10_hits"],
                           info["lost_top10_hits"]]
                    for name, info in report["summary"].items()},
        "encoder_calls": report["encoder_query_calls"],
        "elapsed_seconds": report["elapsed_seconds"],
        "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
