"""Compare generated VLM sticker captions with frozen PUBLIC human EN queries.

Candidate set: same 48 items as existing direct-image benchmark.
Text-only caption retrieval uses Qwen3 document/query embeddings; it does NOT
combine incompatible image/text vector spaces or claim all-positive recall.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from scripts.download_public_stickerqueries_subset import verify_sample
from scripts.eval_public_stickerqueries_crossmodal import hash_stream
from scripts.generate_public_vlm_captions import (
    MMPROJ_SHA256,
    MODEL_SHA256,
    PROMPT,
    RUNNER_SHA256,
)

FIELDS = ("visual_scene", "emotion", "conversational_intent", "humor_context")
VARIANTS = ("scene", "full")


def read_captions(sample_path: Path, study_dir: Path) -> list[dict]:
    frozen = json.loads(sample_path.read_text(encoding="utf-8"))
    rows = verify_sample(frozen)
    protocol = json.loads((study_dir / "protocol.json").read_text(encoding="utf-8"))
    if (protocol.get("study") != "public-stickerqueries-query-blind-vlm-caption-v1"
            or protocol.get("source_sample_sha256") != hash_stream(sample_path)
            or protocol.get("count") != 48):
        raise ValueError("VLM captions do not match frozen public sample")
    expected_contract = {
        "model": MODEL_SHA256,
        "mmproj": MMPROJ_SHA256,
        "binary": RUNNER_SHA256,
        "prompt": hashlib.sha256(PROMPT.encode()).hexdigest(),
    }
    if (protocol.get("model_contract") != expected_contract
            or protocol.get("model_prompt") != PROMPT):
        raise ValueError("VLM model contract or prompt changed")
    captions = []
    for row in rows:
        media = row["sticker_id"]
        stem = Path(media).stem
        original = study_dir / "captions" / f"{stem}.json"
        if not original.is_file():
            raise ValueError(f"Missing VLM result for {media}")
        record = json.loads(original.read_text(encoding="utf-8"))
        image = study_dir / "images" / f"{stem}.png"
        if (record.get("media") != media or not image.is_file()
                or record.get("image_sha256") != hash_stream(image)):
            raise ValueError("VLM image or caption identity changed")
        state = record.get("state")
        fields = record.get("prediction", {}).get("fields")
        if state == "ok":
            if not isinstance(fields, dict) or any(
                not isinstance(fields.get(key), str) for key in FIELDS
            ):
                raise ValueError("VLM reports success without all fields")
        elif state == "invalid":
            fields = None
        else:
            raise ValueError("Unknown VLM generation state")
        captions.append({"media": media, "format": row["format"], "fields": fields})
    return captions


def documents(captions: list[dict], variant: str) -> list[str]:
    if variant not in VARIANTS:
        raise ValueError("Unknown frozen caption ablation")
    texts = []
    for item in captions:
        fields = item["fields"]
        if not fields:
            texts.append("")
        elif variant == "scene":
            texts.append(fields["visual_scene"].strip())
        else:
            texts.append(" | ".join(
                f"{key}: {fields[key].strip()}" for key in FIELDS
                if fields[key].strip()
            ))
    return texts


def quality(sample: dict, docs: list[str], vectors: np.ndarray,
            questions: np.ndarray, image_baseline: dict) -> dict:
    items = verify_sample(sample)
    qrows = [(row["sticker_id"], row["format"], q)
             for row in items for q in row["queries"]]
    nonblank = [i for i, doc in enumerate(docs) if doc]
    if len(docs) != 48 or len(qrows) != 96 or not nonblank:
        raise ValueError("Public candidate/query set changed")
    if questions.shape != (96, 1024) or vectors.shape != (len(nonblank), 1024):
        raise ValueError("Qwen3 document and query vectors have wrong dimensions")
    if any(not np.isfinite(x).all() or
           np.any(abs(np.linalg.norm(x, axis=1) - 1) > .005)
           for x in (vectors, questions)):
        raise ValueError("Unexpected text embedding normalization")
    baseline = image_baseline["metric"]["results"]
    if len(baseline) != 96:
        raise ValueError("Image-only reference count changed")
    cosine = questions @ vectors.T
    result = []
    for qid, (target, fmt, query) in enumerate(qrows):
        original = baseline[qid]
        if (original["sticker_id"], original["query_id"], original["query"]) != (
            target, qid, query
        ):
            raise ValueError("Image baseline query identity changed")
        similarities = {row["sticker_id"]: -math.inf for row in items}
        for column, position in enumerate(nonblank):
            similarities[items[position]["sticker_id"]] = float(cosine[qid, column])
        ranked = sorted(similarities, key=lambda mid: (-similarities[mid], mid))
        result.append({
            "query_id": qid, "media": target, "format": fmt, "query": query,
            "baseline_rank": original["target_rank"],
            "generated_caption_rank": ranked.index(target) + 1,
            "caption_missing": not bool(docs[qid // 2]),
            "top5": ranked[:5],
        })
    return {"rows": result}



def summarize(rows: list[dict]) -> dict:
    if len(rows) != 96:
        raise ValueError("Expected 96 independent public queries")
    result = {}
    for name in ("all", "png", "gif", "webm"):
        subset = [x for x in rows if name == "all" or x["format"] == name]
        if not subset:
            raise ValueError("Empty media stratum")
        original = [x["baseline_rank"] for x in subset]
        generated = [x["generated_caption_rank"] for x in subset]
        result[name] = {
            "queries": len(subset),
            "missing_caption_queries": sum(x["caption_missing"] for x in subset),
            "baseline_target_hits": {str(k): sum(v <= k for v in original)
                                     for k in (1, 5, 10, 30)},
            "generated_target_hits": {str(k): sum(v <= k for v in generated)
                                      for k in (1, 5, 10, 30)},
            "baseline_mrr": round(sum(1 / v for v in original) / len(subset), 6),
            "generated_mrr": round(sum(1 / v for v in generated) / len(subset), 6),
            "target_ranks_better": sum(new < old for old, new in zip(original, generated)),
            "target_ranks_worse": sum(new > old for old, new in zip(original, generated)),
        }
    return result


def paired_intervals(rows: list[dict], *, draws: int = 20_000) -> dict:
    if len(rows) != 96 or draws < 100:
        raise ValueError("Expected fixed 48 clusters and adequate bootstrap draws")
    for i in range(0, 96, 2):
        if rows[i]["media"] != rows[i + 1]["media"]:
            raise ValueError("Two same-image queries required per bootstrap cluster")
    old = np.array([x["baseline_rank"] for x in rows], dtype=np.int32).reshape(48, 2)
    new = np.array([x["generated_caption_rank"] for x in rows],
                   dtype=np.int32).reshape(48, 2)
    boot = np.random.default_rng(20261027).integers(0, 48, size=(draws, 48))
    output = {}
    for label, fn in (
        ("hit@1", lambda x: (x <= 1).astype(float)),
        ("hit@5", lambda x: (x <= 5).astype(float)),
        ("hit@10", lambda x: (x <= 10).astype(float)),
        ("hit@30", lambda x: (x <= 30).astype(float)),
        ("mrr", lambda x: 1 / x),
    ):
        diff = fn(new) - fn(old)
        samples = diff.mean(axis=1)[boot].mean(axis=1)
        ci = np.quantile(samples, [.025, .975])
        output[label] = {
            "delta": round(float(diff.mean()), 6),
            "cluster_bootstrap_95ci": [round(float(x), 6) for x in ci],
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sample", "vlm-study", "image-baseline", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    sample, study, image_file, output = (
        a.sample.resolve(), a.vlm_study.resolve(),
        a.image_baseline.resolve(), a.output.resolve()
    )
    if output.exists() or output.parent != study or not image_file.is_file():
        parser.error("Fresh result file required inside the public VLM study")
    frozen = json.loads(sample.read_text(encoding="utf-8"))
    baseline = json.loads(image_file.read_text(encoding="utf-8"))
    if (baseline.get("sample_sha256") != hash_stream(sample)
            or baseline.get("model") != "google/embeddinggemma-2-gguf"):
        parser.error("Wrong original frozen EmbeddingGemma2 image study")
    captions = read_captions(sample, study)

    from app import config
    from app.text_embed import get_shared_text_embedder, unload_shared_text_embedder
    if not config.TEXT_EMBED_ENABLED:
        parser.error("Dedicated Qwen3 text encoder must be configured")
    model_path = Path(config.TEXT_EMBED_MODEL_PATH).expanduser().resolve()
    if not model_path.is_file():
        parser.error("Local Qwen3 embedding model missing")
    all_questions = [q for row in frozen["items"] for q in row["queries"]]
    engine = get_shared_text_embedder()
    try:
        if engine.model_id() != "qwen3-embedding-0.6b-q8":
            raise ValueError("Wrong Qwen3 embedding model contract")
        questions = np.asarray(engine.embed_texts(all_questions, is_query=True),
                               dtype=np.float32)
        results = {}
        for variant in VARIANTS:
            docs = documents(captions, variant)
            active = [x for x in docs if x]
            vectors = np.asarray(engine.embed_texts(active, is_query=False),
                                 dtype=np.float32)
            metrics = quality(frozen, docs, vectors, questions, baseline)
            results[variant] = {
                "document_count": len(active),
                **metrics,
                "summary": summarize(metrics["rows"]),
                "paired_bootstrap": paired_intervals(metrics["rows"]),
            }
    finally:
        unload_shared_text_embedder()
    report = {
        "study": "public-48-query-blind-vlm-captions-vs-image-v1",
        "status": "EXPLORATORY_NO_PRODUCTION_DEPLOYMENT",
        "frozen_sample_sha256": hash_stream(sample),
        "image_baseline_sha256": hash_stream(image_file),
        "caption_protocol_sha256": hash_stream(study / "protocol.json"),
        "text_model": {"id": "qwen3-embedding-0.6b-q8",
                       "weights_sha256": hash_stream(model_path),
                       "query_prefix": config.TEXT_EMBED_QUERY_PREFIX.replace("\\n", "\n")},
        "generated": results,
        "limitations": [
            "96 human EN queries for only 48 public candidate images, not a large retrieval index",
            "Original target is ONE known positive, not exhaustive precision or nDCG",
            "Scene and four-field variants predeclared; never tuned on these queries",
            "A pretrained VLM could have seen public stickers in training; unknown",
            "One model, one prompt; generated output can hallucinate emotion or intent",
            "No proof of Russian, mixed Cyrillic, GIF OCR or production hybrid-search gain",
            "Bootstrap clustered by sticker does not repair sample selection bias",
            "No private Telegram media were uploaded; no live index or bot changed",
        ],
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")
    os.chmod(output, 0o600)
    print(json.dumps({
        variant: {"summary": results[variant]["summary"]["all"],
                  "bootstrap": results[variant]["paired_bootstrap"]["hit@10"]}
        for variant in VARIANTS
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
