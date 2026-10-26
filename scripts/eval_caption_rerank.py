"""Offline top-five-only A/B: rank VLM scene/intent captions vs existing search.

Original query/candidates were frozen *before* local captions. Labels are
assistant-curated, not independent human truth. No search index or DB changes.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from scripts.eval_vlm_caption_shadow import hash_file

SEED = 20261026
WEIGHTS = (0.25, 0.5, 1.0)
FIELDS = ("scene", "reaction", "combined")
RRF_K = 60


def documents(fields: dict[str, str]) -> dict[str, str]:
    scene = fields["visual_scene"].strip()
    reaction = ". ".join(
        fields[key].strip()
        for key in ("emotion", "conversational_intent", "humor_context")
    )
    return {
        "scene": scene,
        "reaction": reaction,
        "combined": f"{scene}. {reaction}",
    }


def fused_rank(
    ids: list[int], semantic_scores: dict[int, float], weight: float,
) -> list[int]:
    """Rerank only existing top-five IDs; no introduction of oracle targets."""
    if weight < 0 or weight > 1:
        raise ValueError("Invalid weight")
    if len(ids) != len(set(ids)) or set(ids) != set(semantic_scores):
        raise ValueError("Candidate mismatch")
    if not all(np.isfinite(v) for v in semantic_scores.values()):
        raise ValueError("Non-finite semantic scores")
    if weight == 0:
        return list(ids)
    second = sorted(ids, key=lambda mid: (-semantic_scores[mid], mid))
    semantic_rank = {mid: i for i, mid in enumerate(second, 1)}
    base_rank = {mid: i for i, mid in enumerate(ids, 1)}
    return sorted(
        ids,
        key=lambda mid: (
            -(1.0 / (RRF_K + base_rank[mid])
              + weight / (RRF_K + semantic_rank[mid])),
            base_rank[mid],
        ),
    )


def positive_rank(ids: list[int], target_id: int) -> int | None:
    return ids.index(target_id) + 1 if target_id in ids else None


def retrieval_metrics(items: list[dict], method: str) -> dict:
    ranks = [item["ranks"][method] for item in items]
    size = len(items)
    if not size:
        return {"queries": 0}
    baseline = [item["ranks"]["original"] for item in items]
    changes = [
        {"case": item["case"], "from": base, "to": new}
        for item, base, new in zip(items, baseline, ranks, strict=True)
        if base != new
    ]
    return {
        "queries": size,
        "hit1": sum(rank == 1 for rank in ranks),
        "hit3": sum(rank is not None and rank <= 3 for rank in ranks),
        "hit5": sum(rank is not None for rank in ranks),
        "mrr5": round(sum(1.0 / rank for rank in ranks if rank) / size, 5),
        "rescued_hit1": sum(
            base != 1 and new == 1 for base, new in zip(baseline, ranks, strict=True)
        ),
        "lost_hit1": sum(
            base == 1 and new != 1 for base, new in zip(baseline, ranks, strict=True)
        ),
        "rank_changes": changes,
    }


def validate_caption_files(
    manifest: dict, caption_dir: Path, manifest_hash: str,
) -> tuple[dict[int, dict[str, str]], dict[str, int]]:
    good = {}
    status = {"ok": 0, "invalid": 0, "missing": 0}
    expected_ids = {int(mid) for mid in manifest["candidates"]}
    contract = None
    for mid in sorted(expected_ids):
        file = caption_dir / f"{mid}.json"
        if not file.is_file():
            status["missing"] += 1
            continue
        entry = json.loads(file.read_text(encoding="utf-8"))
        if entry["id"] != mid or entry["fingerprint"]["manifest_sha256"] != manifest_hash:
            raise ValueError(f"Caption ID/manifest mismatch at {mid}")
        if contract is None:
            contract = entry["fingerprint"]
        if entry["fingerprint"] != contract:
            raise ValueError("Mixed VLM weights/prompt between caption files")
        if entry["state"] != "ok" or not isinstance(entry.get("fields"), dict):
            status["invalid"] += 1
            continue
        values = entry["fields"]
        if any(not isinstance(values.get(key), str) for key in
               ("visual_scene", "emotion", "conversational_intent", "humor_context")):
            status["invalid"] += 1
            continue
        good[mid] = documents(values)
        status["ok"] += 1
    return good, status


def embed_all(
    docs: dict[int, dict[str, str]],
    queries: list[dict],
) -> tuple[dict[str, dict[int, np.ndarray]], list[np.ndarray]]:
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder

    model = get_shared_text_embedder()
    keys = sorted(docs)
    begin = time.monotonic()
    try:
        by_field = {}
        for field in FIELDS:
            vectors = model.embed_texts([docs[mid][field] for mid in keys], is_query=False)
            by_field[field] = dict(zip(keys, vectors, strict=True))
        query_vectors = model.embed_texts([q["query"] for q in queries], is_query=True)
    finally:
        unload_shared_text_embedder()
    print("encoded", len(docs), "media and", len(queries),
          "queries in", round(time.monotonic() - begin, 2), "seconds", flush=True)
    return by_field, query_vectors


def evaluate(
    queries: list[dict], media: dict[str, dict[int, np.ndarray]],
    query_vecs: list[np.ndarray], *,
    shuffle: bool = True,
) -> list[dict]:
    if len(queries) != len(query_vecs):
        raise ValueError("Query vector count mismatch")
    random_ids = sorted(media["combined"])
    shuffled = random_ids.copy()
    random.Random(SEED).shuffle(shuffled)
    randomized_mapping = dict(zip(random_ids, shuffled, strict=True))
    results = []
    for q, vector in zip(queries, query_vecs, strict=True):
        ids = q["baseline_ids"]
        missing = [mid for mid in ids if mid not in media["combined"]]
        positions = {"original": list(ids)}
        if missing:
            for field in FIELDS:
                for weight in WEIGHTS:
                    positions[f"{field}_{weight:g}"] = list(ids)
                positions[f"{field}_only"] = list(ids)
            positions["randomized_1"] = list(ids)
        else:
            for field in FIELDS:
                scores = {mid: float(np.dot(vector, media[field][mid])) for mid in ids}
                for weight in WEIGHTS:
                    positions[f"{field}_{weight:g}"] = fused_rank(ids, scores, weight)
                positions[f"{field}_only"] = sorted(
                    ids, key=lambda mid: (-scores[mid], ids.index(mid))
                )
            scores = {
                mid: float(np.dot(vector, media["combined"][randomized_mapping[mid]]))
                for mid in ids
            }
            positions["randomized_1"] = fused_rank(ids, scores, 1) if shuffle else list(ids)
        results.append({
            "case": f"{q['family']}/{q['lang']}/{q['target_id']}",
            "family": q["family"], "lang": q["lang"],
            "target_id": q["target_id"],
            "caption_complete": not missing,
            "missing_caption_ids": missing,
            "ranks": {key: positive_rank(value, q["target_id"])
                      for key, value in positions.items()},
            "top5": positions,
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "caption-dir", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    a = parser.parse_args()
    manifest, caption_dir, output = (
        a.manifest.resolve(), a.caption_dir.resolve(), a.output.resolve()
    )
    if not manifest.is_file() or not caption_dir.is_dir() or output.exists():
        parser.error("Manifest, caption directory must exist; output must be new")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("study") != "frozen-mixed-top5-caption-rerank-v1":
        parser.error("Unrecognized candidate manifest")
    captions, statuses = validate_caption_files(data, caption_dir, hash_file(manifest))
    if statuses["missing"] > 0:
        parser.error("Missing caption files: rerank requires completed caption study")
    if not captions:
        parser.error("No valid captions")
    from app import config
    if not config.TEXT_EMBED_ENABLED:
        parser.error("Required dedicated Qwen3 text encoder is disabled")
    start = time.monotonic()
    vectors, query_vectors = embed_all(captions, data["queries"])
    rows = evaluate(data["queries"], vectors, query_vectors)
    methods = list(rows[0]["ranks"])
    groups = {
        f"{family}_{lang}": [q for q in rows if q["family"] == family and q["lang"] == lang]
        for family in ("visual", "gif") for lang in ("en", "ru")
    }
    groups["all"] = rows
    groups["complete_captions"] = [q for q in rows if q["caption_complete"]]
    report = {
        "study": "shadow-vlm-scene-reaction-rerank-top5-v1",
        "source_manifest_sha256": hash_file(manifest),
        "caption_files": statuses,
        "caption_generation": "Qwen2-VL 2B Q4, local GGUF, generic query-blind scene/reaction",
        "text_embedding": "Qwen3 0.6B GGUF Q8, doc/query vectors (separate from visual encoder)",
        "rrf_k": RRF_K, "weights": WEIGHTS,
        "caption_coverage_queries": len(groups["complete_captions"]),
        "counts": {name: {method: retrieval_metrics(group, method)
                          for method in methods} for name, group in groups.items()},
        "rows": rows,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "limitations": [
            "Only existing top5 reranked: hit@5 is fixed; cannot improve recall beyond top5",
            "Frozen queries are assistant-authored, not independent human judgments",
            "Caption data limited to the union of baseline candidates, not whole index",
            "Invalid captions cause per-query original fallback, reducing treatment coverage",
            "No measured runtime bot latency, quality outside top5, or human false positives",
            "Shuffled-caption negative control is fixed-seed, not a hypothesis test",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    for group in ("visual_en", "visual_ru", "gif_en", "gif_ru", "all", "complete_captions"):
        baseline = report["counts"][group]["original"]
        print(group, "baseline", baseline["hit1"], "/", baseline["queries"],
              "mrr", baseline["mrr5"], "complete",
              sum(q["caption_complete"] for q in groups[group]))
        for method in methods[1:]:
            m = report["counts"][group][method]
            print(" ", method, "hit1", m["hit1"], "mrr", m["mrr5"],
                  "rescued", m["rescued_hit1"], "lost", m["lost_hit1"])
    print("output", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
