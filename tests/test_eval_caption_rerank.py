"""Query-blind caption reranker must preserve candidates and unscored fallbacks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.eval_caption_rerank import (
    documents,
    evaluate,
    fused_rank,
    positive_rank,
    retrieval_metrics,
    validate_caption_files,
)


def test_documents_keep_scene_and_reaction_separate():
    source = {
        "visual_scene": "cat asleep", "emotion": "calm",
        "conversational_intent": "say goodnight",
        "humor_context": "exaggerated sleep",
    }
    out = documents(source)
    assert out["scene"] == "cat asleep"
    assert "goodnight" in out["reaction"]
    assert "cat asleep" not in out["reaction"]
    assert out["scene"] in out["combined"]
    assert out["reaction"] in out["combined"]


def test_fusion_is_rank_based_no_target_injection():
    ids = [1, 2, 3, 4]
    similarity = {1: 0.1, 2: 0.99, 3: 0.7, 4: 0.3}
    assert fused_rank(ids, similarity, weight=0) == ids
    chosen = fused_rank(ids, similarity, weight=1)
    assert chosen[0] == 2
    assert sorted(chosen) == ids
    with pytest.raises(ValueError):
        fused_rank(ids, {1: 0.9}, weight=1)
    with pytest.raises(ValueError):
        fused_rank(ids, similarity, weight=4)
    assert positive_rank(ids, 999) is None


def test_incomplete_caption_falls_back_without_implicitly_favoring_others():
    q = [
        {"family": "visual", "lang": "en", "target_id": 3,
         "query": "person waves", "baseline_ids": [1, 2, 3]},
        {"family": "gif", "lang": "ru", "target_id": 2,
         "query": "привет", "baseline_ids": [1, 2, 4, 5]},
    ]
    one = np.zeros(1024, dtype=np.float32)
    one[0] = 1
    other = np.zeros(1024, dtype=np.float32)
    other[1] = 1
    mid4 = one * .8 + other * .6
    mid5 = one * .5 + other * .866
    vectors = {
        field: {1: other, 2: one, 4: mid4, 5: mid5}
        for field in ("scene", "reaction", "combined")
    }
    rows = evaluate(q, vectors, [one, one])
    assert rows[0]["caption_complete"] is False
    assert rows[0]["ranks"]["combined_1"] == 3
    assert rows[0]["top5"]["combined_1"] == q[0]["baseline_ids"]
    assert rows[0]["top5"]["combined_only"] == q[0]["baseline_ids"]
    assert rows[1]["caption_complete"] is True
    assert sorted(rows[1]["top5"]["combined_1"]) == [1, 2, 4, 5]
    assert rows[1]["ranks"]["original"] == 2
    assert rows[1]["ranks"]["combined_1"] == 1
    assert rows[1]["ranks"]["combined_only"] == 1


def test_retrieval_metrics_count_rescues_and_regressions_separately():
    rows = [
        {"case": "1", "ranks": {"original": 2, "new": 1}},
        {"case": "2", "ranks": {"original": 1, "new": 3}},
        {"case": "3", "ranks": {"original": None, "new": None}},
    ]
    m = retrieval_metrics(rows, "new")
    assert m["hit1"] == 1
    assert m["hit3"] == 2
    assert m["hit5"] == 2
    assert m["rescued_hit1"] == 1
    assert m["lost_hit1"] == 1
    assert m["mrr5"] == round((1 + 1 / 3) / 3, 5)


def test_manifest_binding_protects_against_stale_caption(tmp_path: Path):
    captions = tmp_path / "captions"
    captions.mkdir()
    entry = {
        "id": 4,
        "fingerprint": {"manifest_sha256": "snapshot-sha"},
        "state": "ok",
        "fields": {
            "visual_scene": "a cat", "emotion": "happy",
            "conversational_intent": "hello", "humor_context": "none",
        },
    }
    (captions / "4.json").write_text(json.dumps(entry))
    manifest = {"candidates": {"4": {}, "5": {}}}
    good, counts = validate_caption_files(manifest, captions, "snapshot-sha")
    assert counts == {"ok": 1, "invalid": 0, "missing": 1}
    assert good[4]["scene"] == "a cat"
    with pytest.raises(ValueError, match="manifest mismatch"):
        validate_caption_files(manifest, captions, "different-sha")
