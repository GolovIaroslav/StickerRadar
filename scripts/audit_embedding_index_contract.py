"""Read-only numerical and provenance audit of the frozen StickerRadar vector index.

Does not decode private images, start embedding servers, or mutate SQLite.
Vectors with the same dimension but different model_name are never combined.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np

from scripts.eval_vlm_caption_shadow import hash_file

KNOWN_DIMENSIONS = {
    "google/siglip2-base-patch16-224": 768,
    "google/embeddinggemma-2-gguf": 768,
    "qwen3-embedding-0.6b-q8": 1024,
}
NORM_TOLERANCE = 0.005


def audit_vectors(conn: sqlite3.Connection, table: str) -> dict:
    if table not in ("frame_embeddings", "media_text_embeddings"):
        raise ValueError("Unknown table")
    groups: dict[str, dict] = {}
    for model, dim, binary in conn.execute(
        f"SELECT model_name, dim, vector FROM {table} ORDER BY model_name"
    ):
        group = groups.setdefault(model, {
            "count": 0, "dimension": KNOWN_DIMENSIONS.get(model),
            "unexpected_dimension": 0, "malformed_blob": 0,
            "non_finite": 0, "non_unit": 0,
            "maximum_normalization_error": 0.0,
        })
        group["count"] += 1
        if dim != KNOWN_DIMENSIONS.get(model):
            group["unexpected_dimension"] += 1
        if dim <= 0 or len(binary) != dim * 4:
            group["malformed_blob"] += 1
            continue
        v = np.frombuffer(binary, dtype="<f4")
        if not np.isfinite(v).all():
            group["non_finite"] += 1
            continue
        norm = float(np.linalg.norm(v))
        error = abs(1.0 - norm)
        group["maximum_normalization_error"] = max(
            group["maximum_normalization_error"], error
        )
        if not math.isfinite(norm) or error > NORM_TOLERANCE:
            group["non_unit"] += 1
    return groups


def inspect(snapshot: Path) -> dict:
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise ValueError("SQLite integrity check failed")
        foreign = conn.execute("PRAGMA foreign_key_check").fetchall()
        frames = audit_vectors(conn, "frame_embeddings")
        texts = audit_vectors(conn, "media_text_embeddings")
        stale_text = conn.execute(
            "SELECT model_name, COUNT(*) "
            "FROM media_text_embeddings t "
            "JOIN media_items m ON m.id=t.media_id "
            "WHERE COALESCE(t.source_text,'') <> COALESCE(m.ocr_text,'') "
            "GROUP BY model_name"
        ).fetchall()
        metadata = {
            "media_items": conn.execute("SELECT count(*) FROM media_items").fetchone()[0],
            "media_frames": conn.execute("SELECT count(*) FROM media_frames").fetchone()[0],
            "media_fts": conn.execute("SELECT count(*) FROM media_fts").fetchone()[0],
            "media_ocr_fts": conn.execute("SELECT count(*) FROM media_ocr_fts").fetchone()[0],
        }
        dangling_sources = conn.execute(
            "SELECT COUNT(*) FROM media_text_embeddings t "
            "LEFT JOIN media_items m ON m.id=t.media_id WHERE m.id IS NULL"
        ).fetchone()[0]
    flags = [
        (table, model, key, value)
        for table, groups in (("frame", frames), ("text", texts))
        for model, item in groups.items()
        for key in ("unexpected_dimension", "malformed_blob", "non_finite", "non_unit")
        if (value := item[key]) != 0
    ]
    if foreign:
        flags.append(("sqlite", "foreign_keys", "violations", len(foreign)))
    if stale_text:
        flags.append(("text", "source_text", "stale", sum(count for _, count in stale_text)))
    if dangling_sources:
        flags.append(("text", "source_text", "dangling", dangling_sources))
    if metadata["media_fts"] != metadata["media_items"]:
        flags.append(("fts", "media", "count_mismatch", 1))
    if metadata["media_ocr_fts"] != metadata["media_items"]:
        flags.append(("fts", "ocr", "count_mismatch", 1))
    return {
        "study": "frozen-model-vector-contract-v1",
        "snapshot_sha256": hash_file(snapshot),
        "snapshot_size_bytes": snapshot.stat().st_size,
        "known_dimensions": KNOWN_DIMENSIONS,
        "normalization_tolerance": NORM_TOLERANCE,
        "frame_models": frames,
        "text_models": texts,
        "tables": metadata,
        "stale_text_sources": dict(stale_text),
        "foreign_key_violations": len(foreign),
        "issues": flags,
        "valid": not flags,
        "limitations": [
            "A vector with correct dimensions/norm can still encode the wrong semantic content",
            "Cross-modal compatibility cannot be inferred from matching dimensions",
            "Equal FTS row counts do not prove correct lexical index contents",
            "Does not evaluate model quality, OCR accuracy or retrieval relevance",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    snapshot, output = args.snapshot.resolve(), args.output.resolve()
    if output.exists():
        parser.error("Do not overwrite a saved vector contract audit")
    if not output.is_relative_to(snapshot.parent.parent):
        parser.error("Audit report must remain in private diagnostics")
    data = inspect(snapshot)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({
        "models": {key: len(data[key]) for key in ("frame_models", "text_models")},
        "issues": data["issues"], "valid": data["valid"], "report": str(output),
    }, ensure_ascii=False))
    return 0 if data["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
