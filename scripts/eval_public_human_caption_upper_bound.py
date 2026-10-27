"""Test an optimistic caption-index scenario using PUBLIC human-authored descriptions.

Withhold the two frozen queries from each image's source annotations before
embedding the remaining labels. It is NOT an evaluation of generated captions,
OCR accuracy or true multi-positive search relevance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from scripts.eval_public_stickerqueries_crossmodal import hash_stream


def prepare(sample: dict, csv_bytes: bytes) -> list[dict]:
    if sample.get("selected_stickers") != 48 or sample.get("selected_queries") != 96:
        raise ValueError("Unknown or incomplete frozen public sample")
    if hashlib.sha256(csv_bytes).hexdigest() != sample["source_csv_sha256"]:
        raise ValueError("Human annotation source changed")
    records = list(csv.DictReader(csv_bytes.decode("utf-8-sig").splitlines()))
    sources = {r["sticker_id"]: r["labeled_queries"] for r in records}
    if len(records) != 1115 or len(sources) != 1115:
        raise ValueError("Unrecognized source corpus")
    docs = []
    for item in sample["items"]:
        texts = [" ".join(t.split()) for t in sources[item["sticker_id"]].split(",")]
        held = {x.strip().casefold() for x in item["queries"]}
        if len(held) != 2:
            raise ValueError("Expected exactly two held-out queries")
        labels = list(dict.fromkeys(t for t in texts if t and t.casefold() not in held))
        if any(label.casefold() in held for label in labels):
            raise ValueError("Exact held-out text leaked into index")
        docs.append({
            "sticker_id": item["sticker_id"],
            "format": item["format"],
            "held_out_queries": item["queries"],
            "remaining_caption_text": " ; ".join(labels),
            "remaining_label_count": len(labels),
        })
    return docs


def grade(docs: list[dict], vectors: np.ndarray,
          queries: np.ndarray, baseline: dict) -> dict:
    indexed = [i for i, doc in enumerate(docs) if doc["remaining_caption_text"]]
    n_queries = sum(len(doc["held_out_queries"]) for doc in docs)
    if len(docs) != 48 or len(indexed) < 40 or n_queries != 96:
        raise ValueError("Unexpected caption sample")
    if (vectors.shape != (len(indexed), 1024)
            or queries.shape != (n_queries, 1024)):
        raise ValueError("Wrong Qwen3 text vector shape")
    for rows in (vectors, queries):
        if not np.isfinite(rows).all() or np.any(abs(np.linalg.norm(rows, axis=1) - 1) > .005):
            raise ValueError("Invalid text vector normalization")
    base = baseline["metric"]["results"]
    if len(base) != 96:
        raise ValueError("Wrong original image-only baseline")
    scores = queries @ vectors.T
    rows = []
    query_id = 0
    for source in docs:
        for label in source["held_out_queries"]:
            original = base[query_id]
            if (original["query_id"] != query_id
                    or original["sticker_id"] != source["sticker_id"]
                    or original["query"] != label):
                raise ValueError("Frozen original query identity changed")
            values = {x["sticker_id"]: -math.inf for x in docs}
            for col, doc_index in enumerate(indexed):
                values[docs[doc_index]["sticker_id"]] = float(scores[query_id, col])
            ranking = sorted(values, key=lambda key: (-values[key], key))
            rank = ranking.index(source["sticker_id"]) + 1
            rows.append({
                "query_id": query_id, "sticker_id": source["sticker_id"],
                "format": source["format"], "query": label,
                "baseline_image_rank": original["target_rank"],
                "human_caption_rank": rank,
                "target_has_remaining_human_captions": bool(source["remaining_caption_text"]),
            })
            query_id += 1
    output = {}
    for fmt in ("all", "png", "gif", "webm"):
        part = [row for row in rows if fmt == "all" or row["format"] == fmt]
        output[fmt] = {
            "queries": len(part),
            "missing_target_caption_queries": sum(not x["target_has_remaining_human_captions"] for x in part),
            "baseline_hits": {str(k): sum(x["baseline_image_rank"] <= k for x in part) for k in (1, 5, 10, 30)},
            "caption_hits": {str(k): sum(x["human_caption_rank"] <= k for x in part) for k in (1, 5, 10, 30)},
            "baseline_mrr": round(sum(1/x["baseline_image_rank"] for x in part)/len(part), 6),
            "caption_mrr": round(sum(1/x["human_caption_rank"] for x in part)/len(part), 6),
            "better_ranks": sum(x["human_caption_rank"] < x["baseline_image_rank"] for x in part),
            "worse_ranks": sum(x["human_caption_rank"] > x["baseline_image_rank"] for x in part),
        }
    return {"summary": output, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sample", "csv", "image-baseline", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    sample, csv_file, old_file, output = (
        a.sample.resolve(), a.csv.resolve(), a.image_baseline.resolve(), a.output.resolve()
    )
    if output.exists() or output.parent != sample.parent:
        p.error("Output must be new and next to public frozen sample")
    payload = json.loads(sample.read_text())
    baseline = json.loads(old_file.read_text())
    if (baseline["sample_sha256"] != hash_stream(sample)
            or baseline["model"] != "google/embeddinggemma-2-gguf"):
        p.error("Image-only reference does not match public study")
    docs = prepare(payload, csv_file.read_bytes())
    from app import config
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if not config.TEXT_EMBED_ENABLED or config.TEXT_EMBED_BACKEND.lower() != "llamacpp":
        p.error("Expected local Qwen3 embedding backend")
    try:
        engine = get_shared_text_embedder()
        if engine.model_id() != "qwen3-embedding-0.6b-q8":
            raise ValueError("Not the Qwen3 text-only reference")
        names = [x["remaining_caption_text"] for x in docs if x["remaining_caption_text"]]
        questions = [q for doc in docs for q in doc["held_out_queries"]]
        indexed = np.asarray(engine.embed_texts(names, is_query=False))
        user = np.asarray(engine.embed_texts(questions, is_query=True))
        result = grade(docs, indexed, user, baseline)
    finally:
        unload_shared_text_embedder()
    report = {
        "study": "public-human-caption-optimistic-upper-bound-v1",
        "status": "HUMAN_ORACLE_DESCRIPTIONS_NOT_AVAILABLE_IN_PRODUCTION",
        "frozen_sample_sha256": hash_stream(sample),
        "public_csv_sha256": hash_stream(csv_file),
        "image_baseline_sha256": hash_stream(old_file),
        "text_model": "qwen3-embedding-0.6b-q8",
        "documents": len(names), "queries": len(questions),
        **result,
        "limitations": [
            "Human descriptions from SAME annotation source as held-out queries, not independent captioners",
            "Exact selected queries are removed from target documents; conceptual overlap remains",
            "A missing caption index is ranked last, not silently excluded",
            "These human descriptions do not exist for private Telegram media",
            "This is an optimistic scenario, not generated VLM captions or real OCR",
            "The two systems differ in information source; NOT a model-only A/B",
            "Only one original target is labeled per query; no Precision, nDCG, or exhaustive Recall",
        ],
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.chmod(output, 0o600)
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
