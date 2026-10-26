"""Evaluate frozen independent RU/EN queries on local search and text-tail rescue.

The target is the image shown to the human author BEFORE query creation.
This measures target retrieval, not all-positive recall or graded relevance.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from scripts.eval_intent_gate import compute_scores
from scripts.eval_mixed_recall_depth import find_rank, score
from scripts.eval_text_rescue_tail import MARGIN, rescue_tail
from scripts.eval_vlm_caption_shadow import hash_file
from scripts.verify_local_text_model import verify_text_model

SEED = 20261026
TOP_K = 50


def validate_freeze(frozen: dict, packet: dict) -> list[dict]:
    if frozen.get("study") != "independent-image-elicited-queries-v1":
        raise ValueError("Unknown query study")
    if frozen.get("status") != "FROZEN_SELF_REPORTED_HUMAN_QUERIES_NOT_VERIFIED":
        raise ValueError("Queries are not a frozen human-submitted study")
    rows = frozen.get("query_rows")
    if not isinstance(rows, list) or len(rows) != 128:
        raise ValueError("Expected exactly 128 independent queries")
    sampled = {row["blind_code"]: row for row in packet["rows"]}
    if len(sampled) != 32:
        raise ValueError("Private packet requires 32 distinct media")
    observed = set()
    for row in rows:
        code = row["blind_code"]
        if code not in sampled or (
            row["target_id"] != sampled[code]["id"]
            or row["stratum"] != sampled[code]["private_category"]
        ):
            raise ValueError("Human target was changed after query creation")
        reviewer = row["reviewer"]
        lang = row["lang"]
        if reviewer not in ("A", "B") or lang not in ("ru", "en"):
            raise ValueError("Unexpected reviewer or language")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise ValueError("Human query missing")
        identity = (reviewer, lang, code)
        if identity in observed:
            raise ValueError("Duplicate submitted human query identity")
        observed.add(identity)
    if len(observed) != 128:
        raise ValueError("Missing one of the required image/reviewer/language pairs")
    return rows


def evaluate(rows: list[dict], search_fn, text_only_fn, margins: dict[str, float],
             kinds: dict[int, str]) -> list[dict]:
    output = []
    for index, row in enumerate(rows, 1):
        start = time.monotonic()
        baseline = search_fn(
            row["query"], top_k=TOP_K, media_kind=None, active_only=True
        )
        baseline_s = time.monotonic() - start
        ids = [item.media_id for item in baseline]
        if len(set(ids)) != len(ids):
            raise ValueError("Base search returned duplicate media")
        first_kind = kinds.get(ids[0]) if ids else None
        routed = (row["lang"] == "en" and first_kind == "sticker"
                  and margins.get(row["query"], -1) > MARGIN)
        text_seconds = 0.0
        results = baseline
        if routed:
            text_start = time.monotonic()
            secondary = text_only_fn(
                row["query"], top_k=100, media_kind=None, active_only=True
            )
            text_seconds = time.monotonic() - text_start
            results = rescue_tail(baseline, secondary)
        tail = [x.media_id for x in results]
        if len(tail) != len(set(tail)) or tail[:10] != ids[:10]:
            raise ValueError("Unsafe text rescue altered original first page")
        target = int(row["target_id"])
        output.append({
            **row,
            "baseline_rank": find_rank(ids, target),
            "rescue_rank": find_rank(tail, target),
            "routed": routed,
            "baseline_top50": ids,
            "rescue_top50": tail,
            "baseline_seconds": round(baseline_s, 5),
            "extra_text_seconds": round(text_seconds, 5),
        })
        if index % 16 == 0 or index == len(rows):
            print(f"independent search {index}/{len(rows)} complete", flush=True)
    return output


def summary(rows: list[dict], mode: str) -> dict:
    return score([
        {"family": row["stratum"], "lang": row["lang"],
         "target_id": row["target_id"], "query": row["query"],
         "rank": row[f"{mode}_rank"]}
        for row in rows
    ])


def grouped(rows: list[dict]) -> dict:
    subsets = {"all": rows}
    for reviewer in ("A", "B"):
        subsets[f"reviewer_{reviewer}"] = [
            row for row in rows if row["reviewer"] == reviewer
        ]
    for lang in ("ru", "en"):
        subsets[f"lang_{lang}"] = [row for row in rows if row["lang"] == lang]
        for stratum in ("static_ocr", "static_blank", "video", "tgs", "gif"):
            subsets[f"{stratum}_{lang}"] = [
                row for row in rows
                if row["stratum"] == stratum and row["lang"] == lang
            ]
    return {
        key: {
            "baseline": summary(subset, "baseline"),
            "rescue": summary(subset, "rescue"),
            "routed": sum(row["routed"] for row in subset),
            "rank_changes": sum(
                row["baseline_rank"] != row["rescue_rank"] for row in subset
            ),
        } for key, subset in subsets.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "selection", "review-a", "review-b", "frozen", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paths = {
        name: getattr(args, name.replace("-", "_")).resolve()
        for name in ("snapshot", "selection", "review-a", "review-b", "frozen", "output")
    }
    if any(not paths[name].is_file() for name in paths if name != "output"):
        parser.error("Required frozen study input missing")
    if paths["output"].exists() or paths["output"].parent != paths["frozen"].parent:
        parser.error("Output must be a fresh private file beside frozen queries")
    if Path(os.environ.get("DB_PATH", "")).resolve() != paths["snapshot"]:
        parser.error("DB_PATH must use the existing read-only experiment snapshot")
    frozen = json.loads(paths["frozen"].read_text(encoding="utf-8"))
    packet = json.loads(paths["selection"].read_text(encoding="utf-8"))
    for field, key in (("snapshot", "snapshot_sha256"),
                       ("selection", "selection_sha256"),
                       ("review-a", "form_a_sha256"),
                       ("review-b", "form_b_sha256")):
        if frozen.get(key) != hash_file(paths[field]):
            parser.error(f"Frozen source changed after collection: {field}")
    cases = validate_freeze(frozen, packet)

    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != paths["snapshot"] or not config.TEXT_EMBED_ENABLED:
        parser.error("Application is not configured for the frozen snapshot")
    if config.MODEL_NAME != "google/embeddinggemma-2-gguf":
        parser.error("This frozen study expects the EmbeddingGemma2 image model")
    import sqlite3
    with sqlite3.connect(f"file:{paths['snapshot']}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            parser.error("SQLite snapshot failed integrity check")
        kinds = dict(conn.execute("SELECT id, media_kind FROM media_items"))
    seeded = list(cases)
    random.Random(SEED).shuffle(seeded)
    started = time.monotonic()
    try:
        text_model = get_shared_text_embedder()
        if text_model.model_id() != "qwen3-embedding-0.6b-q8":
            raise ValueError("Wrong Qwen3 text index contract")
        prefix = config.TEXT_EMBED_QUERY_PREFIX.replace("\\n", "\n")
        text_contract = verify_text_model(
            text_model,
            model_path=Path(config.TEXT_EMBED_MODEL_PATH),
            port=config.TEXT_EMBED_SERVER_PORT, query_prefix=prefix,
        )
        english = sorted({row["query"] for row in seeded if row["lang"] == "en"})
        values = compute_scores(
            [{"query": query} for query in english], text_model.embed_texts
        )
        margins = {
            query: item["text_score"] - item["visual_score"]
            for query, item in zip(english, values, strict=True)
        }
        result = evaluate(
            seeded, search.search, search._search_without_image_model,
            margins, kinds,
        )
        image_backend = get_shared_embedder()._backend
        if image_backend is None or not all(
            hasattr(image_backend, attr) for attr in ("model", "mmproj")
        ):
            raise ValueError("EmbeddingGemma2 image model did not initialize")
        image_contract = {
            "model_name": config.MODEL_NAME,
            "gguf_basename": image_backend.model.name,
            "gguf_sha256": hash_file(image_backend.model),
            "mmproj_basename": image_backend.mmproj.name,
            "mmproj_sha256": hash_file(image_backend.mmproj),
        }
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    if hash_file(paths["snapshot"]) != frozen["snapshot_sha256"]:
        raise ValueError("Search mutated the supposedly frozen snapshot")
    report = {
        "study": "independent-image-elicited-search-ab-v1",
        "query_manifest_sha256": hash_file(paths["frozen"]),
        "snapshot_sha256": frozen["snapshot_sha256"],
        "selection_sha256": frozen["selection_sha256"],
        "search_source_sha256": hash_file(Path(search.__file__)),
        "text_model_contract": text_contract,
        "image_model_contract": image_contract,
        "evaluation_order_seed": SEED,
        "scope": "media_kind=None, active_only=True, top_k=50",
        "rescue_route": "EN only, baseline first result sticker, frozen Qwen text-prototype margin >0.03",
        "total_seconds": round(time.monotonic()-started, 3),
        "groups": grouped(result),
        "query_rows": result,
        "limitations": [
            "Target was visible to human during query creation (image-elicited task)",
            "Reviewer identities and independence are not verified by software",
            "The 32 selected media are stratified, not a random sample",
            "Only target hit and MRR, not all-positive recall, false positives or nDCG",
            "Tail comparison is exploratory; its rule was developed on prior assistant examples",
            "Search/query model execution occurs only after valid forms and immutable freeze",
        ],
    }
    with paths["output"].open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    os.chmod(paths["output"], 0o600)
    print(json.dumps({
        "queries": len(result), "groups": report["groups"],
        "elapsed": report["total_seconds"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
