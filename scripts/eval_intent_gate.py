"""Zero-shot English query-intent gate over frozen, previously computed A/B ranks.

Classification is based ONLY on query text: fixed semantic prototypes in the
existing local Qwen3 text embedding space. No query media, OCR, target IDs or
relevance labels are exposed to the gate. No search or production DB mutation.

Example:
    python -m scripts.eval_intent_gate --text FILE --visual FILE --gif FILE \
        --output PRIVATE_JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
from scripts.ablate_search_fusion import metrics

TEXT_PROTOTYPES = (
    "A person wants a sticker that communicates a message, joke, greeting, opinion, "
    "warning, or emotional response using words.",
    "A request for something to say to another person in conversation, such as "
    "a written caption, reply, quote, expression, insult, or encouragement.",
)
VISUAL_PROTOTYPES = (
    "A description of the visible contents of an image, such as objects, "
    "people, animals, colors, facial appearance, and shape.",
    "A description of a picture or animation showing scenery, a person's "
    "clothes and pose, physical action, movement, or characters.",
)
MARGINS = (0.0, 0.03)


def file_hash(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def select_route(text_score: float, visual_score: float, margin: float, media_kind: str,
                 *, skip_gifs: bool, first_result_kind: str | None = None,
                 veto_top_gif: bool = False) -> str:
    """Deterministic abstaining gate; no target relevance information."""
    if not all(math.isfinite(v) for v in (text_score, visual_score, margin)):
        raise ValueError("Nonfinite intent score")
    if margin < 0.0:
        raise ValueError("Negative gate margin")
    if skip_gifs and media_kind == "gif":
        return "original"
    if veto_top_gif and first_result_kind == "gif":
        return "original"
    return "rrf_translated_100" if text_score - visual_score > margin else "original"


def compute_scores(
    inputs: list[dict[str, Any]], embed_fn: Any
) -> list[dict[str, Any]]:
    """Encode prototypes and English queries as Qwen documents, not search results.

    Dedicated Qwen3 search instruction targets sticker captions and may bias
    a modality classifier; we deliberately use the common unprefixed text space.
    """
    prompts = [*TEXT_PROTOTYPES, *VISUAL_PROTOTYPES]
    queries = [item["query"] for item in inputs]
    vectors = np.asarray(embed_fn(prompts + queries, is_query=False), dtype=np.float32)
    if vectors.shape != (len(prompts) + len(queries), 1024):
        raise ValueError(f"Qwen3 route embedding dimensions changed: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid Qwen3 vectors")
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    comparisons = vectors[len(prompts):] @ vectors[:len(prompts)].T
    return [
        {
            "text_score": float(max(row[:len(TEXT_PROTOTYPES)])),
            "visual_score": float(max(row[len(TEXT_PROTOTYPES):])),
        }
        for row in comparisons
    ]


def combine(entries: list[dict], scores: list[dict], *, margin: float,
            skip_gifs: bool, veto_top_gif: bool = False) -> dict:
    rows: list[dict] = []
    for entry, score in zip(entries, scores, strict=True):
        routing = select_route(
            score["text_score"], score["visual_score"], margin,
            entry["media_kind"], skip_gifs=skip_gifs,
            first_result_kind=entry.get("original_first_kind"),
            veto_top_gif=veto_top_gif,
        )
        rows.append({
            **entry,
            **score,
            "margin": score["text_score"] - score["visual_score"],
            "route": routing,
            "new_rank": entry["ranks"][routing],
        })
    by_corpus: dict[str, Any] = {}
    for corpus in sorted({item["corpus"] for item in rows}):
        subset = [item for item in rows if item["corpus"] == corpus]
        by_corpus[corpus] = {
            "count": len(subset),
            "translated_routes": sum(item["route"] != "original" for item in subset),
            "original": metrics([item["ranks"]["original"] for item in subset]),
            "gated": metrics([item["new_rank"] for item in subset]),
            "changed": [
                {"id": item["id"], "before": item["ranks"]["original"],
                 "after": item["new_rank"], "query": item["query"],
                 "margin": round(item["margin"], 5)}
                for item in subset if item["new_rank"] != item["ranks"]["original"]
            ],
        }
    return {"by_corpus": by_corpus, "rows": rows}


def read_existing(paths: dict[str, Path], *, default_mixed: bool = False) -> list[dict]:
    entries: list[dict] = []
    for label, path in paths.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        if default_mixed and (
            not data.get("active_only") or not str(data.get("mode", "")).startswith("offline-mixed")
        ):
            raise ValueError("Mixed router requires real active-only unscoped A/B results")
        media_kind = ("mixed" if default_mixed else
                      ("gif" if label in ("gif", "extra_gif") else "sticker"))
        for entry in data["queries"]:
            if not entry["en_query"] or "original" not in entry["ranks"]:
                raise ValueError(f"Broken precomputed A/B: {label}")
            entries.append({
                "corpus": label,
                "media_kind": media_kind,
                "query": entry["en_query"],
                "id": entry["id"],
                "ranks": {k: entry["ranks"][k] for k in
                          ("original", "rrf_translated_100")},
                "original_first_id": (
                    entry["top5"]["original"][0] if default_mixed
                    and entry["top5"]["original"] else None
                ),
            })
    if len({(e["corpus"], e["id"]) for e in entries}) != len(entries):
        raise ValueError("Duplicate IDs in a corpus")
    return entries


def annotate_first_result_kind(entries: list[dict], db_path: Path) -> None:
    """Use the first *retrieved* result, never the labeled target's type."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite snapshot integrity check failed")
        kinds = dict(conn.execute("SELECT id, media_kind FROM media_items"))
    for entry in entries:
        first_id = entry["original_first_id"]
        if first_id is not None and first_id not in kinds:
            raise ValueError("Original first result not found in snapshot")
        entry["original_first_kind"] = kinds.get(first_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("text", "visual", "gif", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--extra-gif", type=Path)
    parser.add_argument("--default-mixed", action="store_true")
    parser.add_argument("--db-snapshot", type=Path)
    args = parser.parse_args()
    paths = {"text": args.text.resolve(), "visual": args.visual.resolve(),
             "gif": args.gif.resolve()}
    if args.extra_gif is not None:
        paths["extra_gif"] = args.extra_gif.resolve()
    output = args.output.resolve()
    if any(not p.is_file() for p in paths.values()) or output.exists():
        parser.error("Existing inputs and fresh output file are required")
    if output in paths.values():
        parser.error("Refusing to overwrite an evaluation input")
    entries = read_existing(paths, default_mixed=args.default_mixed)
    snapshot = args.db_snapshot.resolve() if args.db_snapshot else None
    if snapshot is not None:
        if not args.default_mixed or not snapshot.is_file():
            parser.error("--db-snapshot requires --default-mixed and an existing snapshot")
        reference_hash = file_hash(snapshot)
        for source in paths.values():
            metadata = json.loads(source.read_text(encoding="utf-8"))
            if metadata.get("snapshot_sha256") != reference_hash:
                parser.error("Mixed result and SQLite snapshot hashes disagree")
        annotate_first_result_kind(entries, snapshot)
    started = time.perf_counter()
    try:
        scores = compute_scores(entries, get_shared_text_embedder().embed_texts)
    finally:
        unload_shared_text_embedder()
    elapsed = time.perf_counter() - started
    gates = {}
    for margin in MARGINS:
        prefix = f"margin_{int(round(margin * 100)):02d}"
        gates[prefix + "_all"] = combine(entries, scores, margin=margin, skip_gifs=False)
        if args.default_mixed and snapshot is not None:
            gates[prefix + "_veto_top_gif"] = combine(
                entries, scores, margin=margin, skip_gifs=False, veto_top_gif=True
            )
        elif not args.default_mixed:
            gates[prefix + "_skip_gif"] = combine(
                entries, scores, margin=margin, skip_gifs=True
            )
    report = {
        "experiment": "qwen3-zero-shot-intent-prototypes-v1",
        "frozen_prototypes": {"text": TEXT_PROTOTYPES, "visual": VISUAL_PROTOTYPES},
        "model_contract": "qwen3-embedding-0.6b-q8 last-pooling; unprefixed document vectors",
        "search_scope": "default_mixed_active_only" if args.default_mixed else "scoped",
        "snapshot_sha256": file_hash(snapshot) if snapshot is not None else None,
        "data_sha256": {label: file_hash(path) for label, path in paths.items()},
        "routing_only": "no re-retrieval; select original or precomputed 1:1 EN-RU RRF",
        "scored_queries": len(entries),
        "embed_and_server_start_seconds": round(elapsed, 3),
        "peak_process_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "gates": gates,
        "limitations": [
            "All 68 examples are curated and reuse precomputed ranks.",
            "No random or independent human-intent labels; prototype metrics may overfit.",
            "The gate does not measure actual runtime search or translation latency.",
            "A gate predicting text does not validate that the relevant item contains OCR.",
            "Do not enable in production until separate unseen evaluation.",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    for gate_name, gate in report["gates"].items():
        print(gate_name, {
            label: {"translated_routes": row["translated_routes"],
                    "hit1": [row["original"]["hit@1"], row["gated"]["hit@1"]],
                    "hit10": [row["original"]["hit@10"], row["gated"]["hit@10"]],
                    "mrr": [row["original"]["mrr@50"], row["gated"]["mrr@50"]]}
            for label, row in gate["by_corpus"].items()
        })
    print("output:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
