"""Frozen gallery target ranks, normalized vector space and nested negatives."""
import numpy as np
import pytest

from scripts.eval_public_gallery_stress import bootstrap, grade


def fake():
    targets = [
        {"sticker_id": f"{1234567800000000000+i}.{ext}", "format": ext,
         "queries": [f"human label {i} a", f"human label {i} b"]}
        for i, ext in enumerate(("png", "gif", "webm")[i // 16] for i in range(48))
    ]
    distractors = [
        {"sticker_id": f"{1234567800000000048+i}.{ext}", "format": ext}
        for i, ext in enumerate(("png", "gif", "webm")[(i // 16) % 3]
                                for i in list(range(0, 48)) + list(range(48, 96)))
    ]
    doc = {
        "study": "public-stickerqueries-unseen-gallery-growth-v1",
        "source": "metchee/sticker-queries",
        "revision": "c28a358226990ef183703bb3797c2b4c5b59e73c",
        "source_sha256": "25f9b3927493cee3242223de9407b980931e64a2dc983dfdcb71f116602571ec",
        "gallery_sizes": [48, 96, 144], "queries": 96,
        "excluded_previous_pilot": [f"{111111111111+i}.png" for i in range(48)],
        "targets": targets, "distractors": distractors,
    }
    frames = {"frames": [
        {"sticker_id": row["sticker_id"], "frames": [{"path": "fake.png"}]}
        for row in targets + distractors
    ]}
    images = np.eye(768, dtype=np.float32)[:144].copy()
    queries = np.repeat(images[:48], 2, axis=0)
    return doc, frames, images, queries


def test_new_gallery_target_recall_monotonic_without_scores_tuning():
    doc, frames, images, queries = fake()
    out = grade(doc, frames, images, queries)
    for size in ("48", "96", "144"):
        stats = out["summary"][size]["all"]
        assert stats["n"] == 96
        assert stats["target_hits"]["1"] == 96
        assert stats["target_hits"]["10"] == 96
        assert stats["mrr"] == 1
    assert len(out["ranks"]) == 96
    assert bootstrap(out["ranks"], draws=200)["target@10"]["delta"] == 0


def test_extra_distractor_can_lower_target_rank_but_not_raise_it():
    doc, frames, images, queries = fake()
    # Introduce a higher cosine distractor at position 48 than target #0.
    images[0] = np.array([0.8, 0, 0, 0, 0, 0, 0] + [0] * 761, dtype=np.float32)
    images[0, 200] = 0.6
    # target query #0 still points to original e0, distractor e0 scores 1.0.
    images[48] = np.eye(768, dtype=np.float32)[0]
    out = grade(doc, frames, images, queries)
    assert out["ranks"][0]["ranks"]["48"] == 1
    assert out["ranks"][0]["ranks"]["144"] >= 2
    assert out["summary"]["144"]["all"]["target_hits"]["1"] < 96


@pytest.mark.parametrize("problem", ["wrong_image_dim", "wrong_query_dim", "nan",
                                      "duplicate", "bad_source", "wrong_order"])
def test_fail_closed_on_invalid_vectors_or_gallery(problem):
    doc, frames, img, txt = fake()
    if problem == "wrong_image_dim":
        img = img[:, :32]
    elif problem == "wrong_query_dim":
        txt = txt[:, :32]
    elif problem == "nan":
        txt[0, 0] = np.nan
    elif problem == "duplicate":
        doc["distractors"][0] = doc["targets"][0]
    elif problem == "bad_source":
        doc["source_sha256"] = "bad"
    elif problem == "wrong_order":
        frames["frames"][0]["sticker_id"] = "wrong"
    with pytest.raises(ValueError):
        grade(doc, frames, img, txt)
