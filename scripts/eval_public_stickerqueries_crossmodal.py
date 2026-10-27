"""Evaluate local image/text encoders on frozen PUBLIC human sticker queries.

This is target-retrieval among 48 public items, NOT Precision or nDCG.
No private StickerRadar assets/database are read; no model downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from scripts.prepare_public_stickerqueries_sample import REVISION


def hash_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def grade(sample: dict, frames: dict, image_vectors: np.ndarray,
          text_vectors: np.ndarray) -> dict:
    items = sample["items"]
    manifest = frames["frames"]
    if (len(items) != 48 or len(manifest) != 48
            or [row["sticker_id"] for row in items] !=
               [row["sticker_id"] for row in manifest]):
        raise ValueError("Public sample ordering or identity differs")
    frame_ids = [row["sticker_id"] for row in manifest
                 for frame in row["frames"]]
    queries = [(row["sticker_id"], row["format"], query)
               for row in items for query in row["queries"]]
    if len(queries) != 96 or image_vectors.ndim != 2 or text_vectors.ndim != 2:
        raise ValueError("Wrong public study query / vector shape")
    if (image_vectors.shape[0] != len(frame_ids)
            or text_vectors.shape[0] != len(queries)
            or image_vectors.shape[1] != text_vectors.shape[1]):
        raise ValueError("Incompatible image/text embedding dimensions")
    if not np.isfinite(image_vectors).all() or not np.isfinite(text_vectors).all():
        raise ValueError("Non-finite model vector")
    for vector in (image_vectors, text_vectors):
        if np.any(np.abs(np.linalg.norm(vector, axis=1) - 1) > .005):
            raise ValueError("Unnormalized model embedding")

    raw = text_vectors @ image_vectors.T
    ranked = []
    by_format = {}
    for idx, (target, fmt, query) in enumerate(queries):
        scores = {}
        for col, sticker in enumerate(frame_ids):
            scores[sticker] = max(float(raw[idx, col]), scores.get(sticker, -math.inf))
        ids = sorted(scores, key=lambda mid: (-scores[mid], mid))
        rank = ids.index(target) + 1
        ranked.append({"query_id": idx, "sticker_id": target, "format": fmt,
                       "query": query, "target_rank": rank,
                       "target_score": round(scores[target], 6),
                       "top5_stickers": ids[:5]})
    for label in ("all", "png", "gif", "webm"):
        data = [x for x in ranked if label == "all" or x["format"] == label]
        by_format[label] = {
            "queries": len(data),
            "target_hits": {
                str(k): sum(x["target_rank"] <= k for x in data)
                for k in (1, 5, 10, 30)
            },
            "mrr": round(sum(1 / x["target_rank"] for x in data) / len(data), 6),
            "median_target_rank": float(np.median([x["target_rank"] for x in data])),
        }
    return {"results": ranked, "summary": by_format}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sample", "frames", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", choices=("google/embeddinggemma-2-gguf",
                                     "google/siglip2-base-patch16-224"), required=True)
    a = p.parse_args()
    sample, frames_root, output = a.sample.resolve(), a.frames.resolve(), a.output.resolve()
    source = json.loads(sample.read_text(encoding="utf-8"))
    frames_file = frames_root / "frames_manifest.json"
    manifest = json.loads(frames_file.read_text(encoding="utf-8"))
    if (source["source_revision"] != REVISION
            or manifest["source_sample_sha256"] != hash_stream(sample)
            or len(manifest["frames"]) != 48
            or output.exists() or output.parent != sample.parent):
        p.error("Wrong frozen public sample or unsafe output")
    from app import config
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    if config.MODEL_NAME != a.model:
        p.error("Configured local MODEL_NAME is not the requested public benchmark model")

    image_paths = []
    for row in manifest["frames"]:
        for frame in row["frames"]:
            path = frames_root / frame["path"]
            if (not path.is_file() or not path.resolve().is_relative_to(frames_root)
                    or hash_stream(path) != frame["sha256"]):
                p.error("Public frame missing, changed, or unsafe")
            image_paths.append(path)
    texts = [phrase for row in source["items"] for phrase in row["queries"]]
    embedder = get_shared_embedder()
    begin = time.perf_counter()
    try:
        images, text = [], []
        for i in range(0, len(image_paths), 8):
            images.extend(embedder.embed_images(image_paths[i:i + 8]))
            if (i + 8) % 32 == 0:
                print(f"{a.model} encoded images {min(i+8,len(image_paths))}/{len(image_paths)}", flush=True)
        image_seconds = time.perf_counter() - begin
        for i in range(0, len(texts), 12):
            text.extend(embedder.embed_texts(texts[i:i + 12]))
        text_seconds = time.perf_counter() - begin - image_seconds
        metrics = grade(source, manifest, np.asarray(images), np.asarray(text))
        backend = embedder._backend
        if a.model == "google/embeddinggemma-2-gguf":
            artifacts = [backend.model, backend.mmproj]
        else:
            artifacts = [config.MODEL_ROOT / "embedding-siglip2-base" / "model.safetensors"]
        evidence = [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": hash_stream(path)}
            for path in artifacts
        ]
    finally:
        unload_shared_embedder()
    result = {
        "study": "public-stickerqueries-crossmodal-target-retrieval-v1",
        "status": "PUBLIC_HUMAN_QUERIES_SINGLE_TARGET",
        "model": a.model, "model_artifacts": evidence,
        "sample_sha256": hash_stream(sample),
        "frames_manifest_sha256": hash_stream(frames_file),
        "frames_encoded": len(image_paths), "queries_encoded": len(texts),
        "image_inference_seconds": round(image_seconds, 3),
        "query_inference_seconds": round(text_seconds, 3),
        "metric": metrics,
        "limitations": [
            "Only 48 balanced public stickers, no private Telegram media",
            "Human English queries, no Russian queries",
            "Target hit does not measure precision, exhaustive recall, or nDCG",
            "Candidate set is much smaller than 5909 private items",
            "Uses maximum frame cosine without OCR text, no hybrid search",
            "Two models may use different devices and inference latency",
        ],
    }
    with output.open("x", encoding="utf-8") as dest:
        json.dump(result, dest, ensure_ascii=False, indent=2)
        dest.write("\n")
    os.chmod(output, 0o600)
    print(json.dumps({"model": a.model, "all": metrics["summary"]["all"],
                      "by_format": metrics["summary"], "seconds": result["image_inference_seconds"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
