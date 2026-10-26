"""Read-only model-leg diagnosis for targets missing from frozen mixed top-50.

Describe raw image/text vector ranks and literal evidence. Does not change
ranking, train on target IDs, or claim to explain every post-fusion effect.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.eval_vlm_caption_shadow import hash_file


def media_scores(
    vectors: np.ndarray, media_ids: list[int], query: np.ndarray,
    metadata: dict, is_active,
) -> list[tuple[int, float]]:
    """Maximum cosine per media, accounting for multiple stored frames."""
    if vectors.ndim != 2 or vectors.shape[0] != len(media_ids):
        raise ValueError("Index frame counts inconsistent")
    if query.ndim != 1 or query.shape[0] != vectors.shape[1]:
        raise ValueError("Query and index dimensions disagree")
    scores = vectors @ query
    best: dict[int, float] = {}
    for mid, value in zip(media_ids, scores, strict=True):
        if mid not in metadata or not is_active(metadata[mid]):
            continue
        val = float(value)
        if not np.isfinite(val):
            raise ValueError("Nonfinite similarity")
        best[mid] = max(val, best.get(mid, -float("inf")))
    return sorted(best.items(), key=lambda x: (-x[1], x[0]))


def position(scores: list[tuple[int, float]], mid: int) -> dict:
    for i, (item, score) in enumerate(scores, 1):
        if item == mid:
            return {"rank": i, "cosine": round(score, 6)}
    return {"rank": None, "cosine": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("db-snapshot", "depth-report", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    snapshot, source, output = (
        args.db_snapshot.resolve(), args.depth_report.resolve(), args.output.resolve()
    )
    if not snapshot.is_file() or not source.is_file() or output.exists():
        parser.error("Inputs must exist, output must not exist")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must point to the private snapshot")
    previous = json.loads(source.read_text(encoding="utf-8"))
    if (previous.get("study") != "mixed-depth-recall-v1"
            or previous.get("snapshot_sha256") != hash_file(snapshot)
            or previous.get("expected_top5_drift_count")):
        parser.error("Require verified frozen top50 baseline")
    misses = [q for q in previous["queries"] if q["rank"] is None]
    if not misses:
        parser.error("No frozen misses to diagnose")
    from app import config, db, search
    from app.embeddings import get_shared_embedder, unload_shared_embedder
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Expected snapshot plus dedicated Qwen text branch")
    start = time.monotonic()
    try:
        image = get_shared_embedder()
        text = get_shared_text_embedder()
        image_cache = search._load(image.model_name)
        text_cache = search._load(text.model_id())
        metadata = dict(image_cache.meta)
        metadata.update(text_cache.meta)
        active = {
            mid for mid, row in metadata.items() if search._is_current_media(row)
        }
        records = []
        for case in misses:
            query = case["query"]
            target = case["target_id"]
            img_vec = image.embed_text(query)
            txt_vec = text.embed_text(query, is_query=True)
            image_scores = media_scores(
                image_cache.vecs, image_cache.media_ids, img_vec,
                metadata, search._is_current_media,
            )
            text_scores = media_scores(
                text_cache.text_vecs, text_cache.text_media_ids,
                txt_vec, metadata, search._is_current_media,
            )
            row = metadata.get(target)
            lexical = {
                "fts_metadata_and": search._fts_ranked_ids(
                    query, active, operator="AND"
                ),
                "fts_ocr_and": search._ocr_fts_ranked_ids(
                    query, active, operator="AND"
                ),
            }
            in_final = target in case["top50"]
            if in_final:
                raise RuntimeError("Frozen miss appeared in frozen top50")
            pack = row["set_short_name"] if row is not None else None
            pack_results = sum(
                metadata.get(mid) is not None
                and metadata[mid]["set_short_name"] == pack
                for mid in case["top50"] if pack
            )
            ocr = row["ocr_text"] if row is not None else ""
            records.append({
                "family": case["family"], "lang": case["lang"],
                "target_id": target, "query": query,
                "stored_image_model": image.model_name,
                "stored_text_model": text.model_id(),
                "indexed_image": position(image_scores, target),
                "indexed_ocr_text": position(text_scores, target),
                "best_image_cosine": image_scores[0][1] if image_scores else None,
                "best_text_cosine": text_scores[0][1] if text_scores else None,
                "target_indexed": row is not None,
                "target_ocr_present": bool((ocr or "").strip()),
                "target_ocr_match_score": round(
                    search.ocr_text_match_score(query, ocr), 6
                ) if ocr else None,
                "target_has_metadata_fts_and": target in lexical["fts_metadata_and"],
                "target_has_ocr_fts_and": target in lexical["fts_ocr_and"],
                "target_pack_name": pack,
                "target_pack_count_in_top50": pack_results,
                "image_candidates": len(image_scores),
                "text_candidates": len(text_scores),
                "top5_image_ids": [mid for mid, _ in image_scores[:5]],
                "top5_ocr_text_ids": [mid for mid, _ in text_scores[:5]],
            })
            print(case["family"], case["lang"], target,
                  "image", records[-1]["indexed_image"],
                  "text", records[-1]["indexed_ocr_text"], flush=True)
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    report = {
        "study": "mixed-depth-miss-leg-diagnosis-v1",
        "source_depth_sha256": hash_file(source),
        "snapshot_sha256": hash_file(snapshot),
        "count_misses": len(records),
        "results": records,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "limitations": [
            "Per-channel ranks are *before* hybrid fusion, boosts and pack cap",
            "Raw cosine ranks are diagnostic, not evidence of ground-truth relevance",
            "Assistant-authored source queries and target labels, not human-validated",
            "No changes to weights or live DB",
        ],
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
