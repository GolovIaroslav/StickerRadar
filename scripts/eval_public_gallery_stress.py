"""Measure known-target retrieval as a fresh public candidate gallery grows.

Frozen 48 human-query targets and 96 unseen distractors. No labels are inferred
for the distractors, and non-target candidates are NOT declared irrelevant.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.download_public_stickerqueries_subset import verify_sample
from scripts.eval_public_stickerqueries_crossmodal import hash_stream
from scripts.prepare_public_gallery_stress import REVISION, SOURCE_SHA256

CUTS = (1, 5, 10, 30)
SIZES = (48, 96, 144)


def check_manifest(doc: dict) -> list[dict]:
    if (doc.get("study") != "public-stickerqueries-unseen-gallery-growth-v1"
            or doc.get("revision") != REVISION
            or doc.get("source_sha256") != SOURCE_SHA256
            or doc.get("gallery_sizes") != list(SIZES)):
        raise ValueError("Unknown or altered frozen gallery")
    rows = verify_sample(doc)
    if len(rows) != 144:
        raise ValueError("Gallery missing media")
    return rows


def grade(doc: dict, frames: dict, img: np.ndarray, txt: np.ndarray) -> dict:
    rows = check_manifest(doc)
    originals = frames["frames"]
    if ([x["sticker_id"] for x in originals] != [x["sticker_id"] for x in rows]
            or img.ndim != 2 or txt.shape[0] != 96
            or img.shape[0] != sum(len(x["frames"]) for x in originals)
            or img.shape[1] != txt.shape[1] or img.shape[1] != 768):
        raise ValueError("Image/text index contract, ordering or dimension wrong")
    if (not np.isfinite(img).all() or not np.isfinite(txt).all()
            or np.any(abs(np.linalg.norm(img, axis=1) - 1) > .005)
            or np.any(abs(np.linalg.norm(txt, axis=1) - 1) > .005)):
        raise ValueError("Invalid, unnormalized or non-finite vector")

    # This is one shared model space, then max cosine across sampled media frames.
    dots = txt @ img.T
    media_scores = np.empty((96, 144), dtype=np.float32)
    cursor = 0
    for col, row in enumerate(originals):
        width = len(row["frames"])
        media_scores[:, col] = dots[:, cursor:cursor + width].max(axis=1)
        cursor += width
    qrows = [(row["sticker_id"], row["format"], q)
             for row in doc["targets"] for q in row["queries"]]
    results = []
    for qid, (target, fmt, query) in enumerate(qrows):
        ranks = {}
        for size in SIZES:
            candidates = rows[:size]
            ranked = sorted(
                range(size),
                key=lambda j: (-float(media_scores[qid, j]), candidates[j]["sticker_id"])
            )
            ranks[str(size)] = next(k for k, j in enumerate(ranked, 1)
                                    if candidates[j]["sticker_id"] == target)
        if not ranks["48"] <= ranks["96"] <= ranks["144"]:
            raise ValueError("Adding gallery distractors must not improve target rank")
        results.append({
            "qid": qid, "target_id": target, "format": fmt,
            "query": query, "ranks": ranks,
        })
    summary = {}
    for size in SIZES:
        families = {}
        for family in ("all", "png", "gif", "webm"):
            part = [x for x in results if family == "all" or x["format"] == family]
            values = [x["ranks"][str(size)] for x in part]
            families[family] = {
                "n": len(values),
                "target_hits": {str(k): sum(v <= k for v in values) for k in CUTS},
                "mrr": round(sum(1 / v for v in values) / len(values), 6),
                "median_rank": float(np.median(values)),
            }
        summary[str(size)] = families
    return {"ranks": results, "summary": summary}


def bootstrap(ranks: list[dict], *, draws: int = 20000) -> dict:
    if len(ranks) != 96 or draws < 100:
        raise ValueError("Expected two human queries per 48 targets")
    if any(ranks[2 * i]["target_id"] != ranks[2 * i + 1]["target_id"]
           for i in range(48)):
        raise ValueError("Paired sticker cluster changed")
    a = np.asarray([x["ranks"]["48"] for x in ranks]).reshape(48, 2)
    b = np.asarray([x["ranks"]["144"] for x in ranks]).reshape(48, 2)
    draws_index = np.random.default_rng(20261027).integers(0, 48, size=(draws, 48))
    output = {}
    for label, diff in (
        ("target@1", (b <= 1).astype(float) - (a <= 1).astype(float)),
        ("target@5", (b <= 5).astype(float) - (a <= 5).astype(float)),
        ("target@10", (b <= 10).astype(float) - (a <= 10).astype(float)),
        ("target@30", (b <= 30).astype(float) - (a <= 30).astype(float)),
        ("mrr", 1 / b - 1 / a),
    ):
        if label != "mrr":
            diff = diff.astype(float)
        sampled = diff.mean(axis=1)[draws_index].mean(axis=1)
        output[label] = {
            "delta": round(float(diff.mean()), 6),
            "cluster_bootstrap_95ci": [
                round(float(v), 6) for v in np.quantile(sampled, [.025, .975])
            ],
        }
    return output



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "frames", "previous-baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sample, root, prior, output = (
        args.sample.resolve(), args.frames.resolve(),
        args.previous_baseline.resolve(), args.output.resolve()
    )
    if (not sample.is_file() or output.exists() or not prior.is_file()
            or output.parent != sample.parent):
        parser.error("Pinned study and fresh adjacent output required")
    doc = json.loads(sample.read_text(encoding="utf-8"))
    items = check_manifest(doc)
    old = json.loads(prior.read_text(encoding="utf-8"))
    if old.get("model") != "google/embeddinggemma-2-gguf":
        parser.error("Expected original direct-image EmbeddingGemma2 reference")
    frame_file = root / "frames_manifest.json"
    if not frame_file.is_file():
        parser.error("No prepared local public frame manifest")
    frames = json.loads(frame_file.read_text(encoding="utf-8"))
    if (frames.get("source_sample_sha256") != hash_stream(sample)
            or frames.get("extraction") != "app.inbound_media.extract_inbound_frames FRAME_COUNT=3"):
        parser.error("Frames do not belong to this frozen public study")
    paths = []
    for row, record in zip(items, frames["frames"], strict=True):
        if row["sticker_id"] != record["sticker_id"]:
            parser.error("Frozen public gallery/media order changed")
        for frame in record["frames"]:
            path = (root / frame["path"]).resolve()
            if (not path.is_relative_to(root) or not path.is_file()
                    or hash_stream(path) != frame["sha256"]):
                parser.error("Missing, altered, or escaping public image")
            paths.append(path)

    from app import config
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    if config.MODEL_NAME != "google/embeddinggemma-2-gguf":
        parser.error("Explicit local EmbeddingGemma2 image/text backend required")
    started = time.perf_counter()
    engine = get_shared_embedder()
    image_vectors, query_vectors = [], []
    try:
        for idx in range(0, len(paths), 8):
            image_vectors.extend(engine.embed_images(paths[idx:idx + 8]))
            if (idx // 8 + 1) % 8 == 0:
                print(f"public gallery frames {min(idx + 8, len(paths))}/{len(paths)}",
                      flush=True)
        image_seconds = time.perf_counter() - started
        prompts = [text for row in doc["targets"] for text in row["queries"]]
        for idx in range(0, len(prompts), 12):
            query_vectors.extend(engine.embed_texts(prompts[idx:idx + 12]))
        question_seconds = time.perf_counter() - started - image_seconds
        backend = engine._backend
        artifacts = [
            {"name": path.name, "sha256": hash_stream(path),
             "bytes": path.stat().st_size}
            for path in (backend.model, backend.mmproj)
        ]
        old_artifacts = {(x["name"], x["sha256"]) for x in old["model_artifacts"]}
        if {(x["name"], x["sha256"]) for x in artifacts} != old_artifacts:
            raise ValueError("Local EmbeddingGemma2 model differs from original baseline")
        result = grade(doc, frames, np.asarray(image_vectors, dtype=np.float32),
                       np.asarray(query_vectors, dtype=np.float32))
    finally:
        unload_shared_embedder()
    if (hash_stream(sample) != frames["source_sample_sha256"]
            or not frame_file.is_file()):
        raise ValueError("Frozen public study changed while evaluating")
    report = {
        "study": "public-stickerqueries-unseen-gallery-growth-v1",
        "scope": "only 48 new human-query target images, nested galleries of 48/96/144",
        "sample_sha256": hash_stream(sample),
        "frame_manifest_sha256": hash_stream(frame_file),
        "previous_baseline_sha256": hash_stream(prior),
        "model": "google/embeddinggemma-2-gguf",
        "model_artifacts": artifacts,
        "frames_embedded": len(paths), "queries_embedded": len(query_vectors),
        "image_seconds": round(image_seconds, 3),
        "query_seconds": round(question_seconds, 3),
        "results": result,
        "paired_48_vs_144": bootstrap(result["ranks"]),
        "limitations": [
            "Single known target per human English query, not precision or nDCG",
            "Distractors may themselves be relevant and are not labeled negative",
            "New targets/distractors fixed before model inference; no tuning",
            "144 candidate gallery is far smaller than private 5909 media",
            "Unbalanced deployment: all formats deliberately equally represented",
            "Image-only baseline, no OCR/FTS/fusion and no Russian language",
        ],
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.chmod(output, 0o600)
    print("RESULT", json.dumps({
        "summary": {str(n): result["summary"][str(n)]["all"] for n in SIZES},
        "paired_target10": report["paired_48_vs_144"]["target@10"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
