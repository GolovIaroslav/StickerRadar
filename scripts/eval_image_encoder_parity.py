"""Verify persisted EmbeddingGemma2 image vectors against current local GGUF.

Reads private SQLite snapshot and original local WebP files, never edits media
or DB. The sample is reused exactly from the earlier 12-image VLM experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np

from scripts.eval_vlm_caption_shadow import hash_file

MODEL = "google/embeddinggemma-2-gguf"


def compare(reference: np.ndarray, fresh: np.ndarray) -> dict:
    ref = np.asarray(reference, dtype=np.float32).reshape(-1)
    new = np.asarray(fresh, dtype=np.float32).reshape(-1)
    if ref.shape != (768,) or new.shape != (768,):
        raise ValueError("Mismatched EmbeddingGemma2 visual dimensions")
    if not np.isfinite(ref).all() or not np.isfinite(new).all():
        raise ValueError("Nonfinite embedding")
    a, b = np.linalg.norm(ref), np.linalg.norm(new)
    if min(a, b) < 1e-8:
        raise ValueError("Empty embedding")
    return {
        "cosine": round(float(np.dot(ref, new) / (a * b)), 9),
        "max_abs_error": round(float(np.max(np.abs(ref - new))), 9),
        "stored_norm": round(float(a), 9),
        "fresh_norm": round(float(b), 9),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("db-snapshot", "previous", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    db, previous, output = (
        args.db_snapshot.resolve(), args.previous.resolve(), args.output.resolve()
    )
    if not db.is_file() or not previous.is_file() or output.exists():
        parser.error("Existing inputs and a new output file are required")
    if Path(os.environ.get("DB_PATH", "")).resolve() != db:
        parser.error("DB_PATH must point to the private snapshot")

    previous_rows = json.loads(previous.read_text(encoding="utf-8"))["rows"]
    assert len(previous_rows) == 12
    pairs = []
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as connection:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            parser.error("SQLite snapshot failed integrity check")
        for row in previous_rows:
            item = connection.execute(
                """SELECT mi.local_path, fe.vector, fe.dim, mi.sticker_format
                   FROM media_items mi
                   JOIN media_frames mf ON mf.media_id=mi.id AND mf.frame_index=0
                   JOIN frame_embeddings fe ON fe.frame_id=mf.id AND fe.model_name=?
                   WHERE mi.id=?""",
                (MODEL, row["id"]),
            ).fetchone()
            if item is None or item[2] != 768 or item[3] != "static":
                parser.error("Expected indexed static image with 768-d EmbeddingGemma2")
            path = Path(item[0])
            if not path.is_file():
                parser.error("Original local media missing")
            pairs.append((row["id"], path, np.frombuffer(item[1], dtype=np.float32)))

    from app import config
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    if config.DB_PATH.resolve() != db or config.MODEL_NAME != MODEL:
        parser.error("Application must use snapshot and current EmbeddingGemma2")
    start = time.monotonic()
    try:
        computed = get_shared_embedder().embed_images([p for _, p, _ in pairs])
    finally:
        unload_shared_embedder()
    if len(computed) != len(pairs):
        raise RuntimeError("Missing image vectors")
    results = [
        {"id": mid, **compare(stored, fresh)}
        for (mid, _, stored), fresh in zip(pairs, computed, strict=True)
    ]
    report = {
        "experiment": "embeddinggemma2-image-source-parity12",
        "snapshot_hash": hash_file(db),
        "sample_hash": hash_file(previous),
        "model": MODEL,
        "count": len(results),
        "minimum_cosine": min(x["cosine"] for x in results),
        "maximum_linf": max(x["max_abs_error"] for x in results),
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "max_process_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "results": results,
        "limitations": [
            "Re-embeds original static WebP file; original PNG preview was pruned.",
            "Does not compare against Hugging Face reference model or other modality.",
            "Twelve source-sticker vectors only; no retrieval A/B.",
        ],
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"minimum_cosine": report["minimum_cosine"],
                      "maximum_linf": report["maximum_linf"],
                      "elapsed_seconds": report["elapsed_seconds"],
                      "path": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
