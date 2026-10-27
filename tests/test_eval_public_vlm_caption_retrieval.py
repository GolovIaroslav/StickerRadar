"""Generated captions cannot see benchmark queries or borrow an image vector space."""
import hashlib
import json

import numpy as np
import pytest

from scripts import eval_public_vlm_caption_retrieval as evaluator
from scripts import generate_public_vlm_captions as captioner


def frozen():
    items = [{
        "sticker_id": f"{111111111111+i}.{('png', 'gif', 'webm')[i % 3]}",
        "format": ("png", "gif", "webm")[i % 3],
        "queries": [f"query {i} one", f"query {i} two"],
    } for i in range(48)]
    sample = {
        "study": "public-stickerqueries-human-english-target-retrieval-v1",
        "selected_queries": 96, "items": items,
    }
    captions = [{
        "media": row["sticker_id"], "format": row["format"],
        "fields": {"visual_scene": f"scene {i}", "emotion": "happy",
                   "conversational_intent": "greeting", "humor_context": "unclear"},
    } for i, row in enumerate(items)]
    base = {"metric": {"results": [
        {"query_id": i, "sticker_id": row["sticker_id"], "query": question,
         "target_rank": 1}
        for i, (row, question) in enumerate(
            (row, q) for row in items for q in row["queries"]
        )
    ]}}
    vectors = np.eye(1024, dtype=np.float32)[:48]
    queries = np.repeat(vectors, 2, axis=0)
    return sample, captions, base, vectors, queries


def test_caption_fields_stay_separate_from_queries_and_models():
    _, captions, *_ = frozen()
    visual = evaluator.documents(captions, "scene")
    full = evaluator.documents(captions, "full")
    assert visual[0] == "scene 0"
    assert "emotion: happy" in full[0]
    assert "query 0" not in full[0]
    with pytest.raises(ValueError, match="ablation"):
        evaluator.documents(captions, "imaginary-model")


def test_generated_caption_retrieval_exact_known_targets():
    sample, captions, baseline, vectors, questions = frozen()
    output = evaluator.quality(
        sample, evaluator.documents(captions, "scene"), vectors, questions, baseline
    )
    assert len(output["rows"]) == 96
    assert all(row["generated_caption_rank"] == 1 for row in output["rows"])
    assert all(row["baseline_rank"] == 1 for row in output["rows"])


def test_blank_captions_do_not_disappear_from_candidate_set():
    sample, captions, baseline, vectors, questions = frozen()
    captions[0]["fields"] = None
    docs = evaluator.documents(captions, "full")
    output = evaluator.quality(sample, docs, vectors[1:], questions, baseline)
    assert output["rows"][0]["caption_missing"]
    assert output["rows"][0]["generated_caption_rank"] == 48


def test_rank_scoring_rejects_bad_model_or_baseline_identity():
    sample, captions, baseline, vectors, questions = frozen()
    docs = evaluator.documents(captions, "scene")
    with pytest.raises(ValueError, match="dimensions"):
        evaluator.quality(sample, docs, vectors[:, :768], questions, baseline)
    baseline["metric"]["results"][0]["query"] = "other"
    with pytest.raises(ValueError, match="identity"):
        evaluator.quality(sample, docs, vectors, questions, baseline)


def test_prediction_manifest_rejects_model_media_swap(tmp_path):
    sample, captions, *_ = frozen()
    samplefile = tmp_path / "sample_FROZEN.json"
    samplefile.write_text(json.dumps(sample))
    root = tmp_path / "caption-study"
    (root / "images").mkdir(parents=True)
    (root / "captions").mkdir()
    (root / "protocol.json").write_text(json.dumps({
        "study": "public-stickerqueries-query-blind-vlm-caption-v1",
        "source_sample_sha256": evaluator.hash_stream(samplefile), "count": 48,
        "model_contract": {
            "model": captioner.MODEL_SHA256,
            "mmproj": captioner.MMPROJ_SHA256,
            "binary": captioner.RUNNER_SHA256,
            "prompt": hashlib.sha256(captioner.PROMPT.encode()).hexdigest(),
        },
        "model_prompt": captioner.PROMPT,
    }))
    for row in captions:
        stem = row["media"].split(".")[0]
        image = root / "images" / f"{stem}.png"
        image.write_bytes(b"public-derived-image")
        record = {
            "media": row["media"],
            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "state": "ok", "prediction": {"fields": row["fields"]},
        }
        (root / "captions" / f"{stem}.json").write_text(json.dumps(record))
    result = evaluator.read_captions(samplefile, root)
    assert len(result) == 48
    original = root / "images" / f"{captions[1]['media'].split('.')[0]}.png"
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        evaluator.read_captions(samplefile, root)



def test_generated_caption_study_rejects_wrong_model_fingerprint(tmp_path):
    # Valid 48-entry fixture and then tamper only the pinned VLM model contract.
    sample, captions, *_ = frozen()
    samplefile = tmp_path / "sample_FROZEN.json"
    samplefile.write_text(json.dumps(sample))
    root = tmp_path / "caption-study"
    (root / "images").mkdir(parents=True)
    (root / "captions").mkdir()
    protocol = {
        "study": "public-stickerqueries-query-blind-vlm-caption-v1",
        "source_sample_sha256": evaluator.hash_stream(samplefile), "count": 48,
        "model_contract": {
            "model": "wrong-model-sha",
            "mmproj": captioner.MMPROJ_SHA256,
            "binary": captioner.RUNNER_SHA256,
            "prompt": hashlib.sha256(captioner.PROMPT.encode()).hexdigest(),
        },
        "model_prompt": captioner.PROMPT,
    }
    (root / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="model contract"):
        evaluator.read_captions(samplefile, root)
