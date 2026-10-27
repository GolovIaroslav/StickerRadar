"""Public benchmark uses only same-model normalized image/text vectors."""
import numpy as np
import pytest

from scripts.eval_public_stickerqueries_crossmodal import grade


def inputs():
    source = {
        "items": [
            {"sticker_id": f"sticker{i}.png", "format": ("png","gif","webm")[i%3],
             "queries": [f"query {i}a",f"query {i}b"]}
            for i in range(48)
        ]
    }
    manifest = {"frames": [
        {"sticker_id": row["sticker_id"], "frames": [{"path": f"{i}/frame_000.png"}]}
        for i, row in enumerate(source["items"])
    ]}
    image = np.eye(48, dtype=np.float32)
    queries = np.repeat(image, 2, axis=0)
    return source, manifest, image, queries


def test_ranked_targets_without_assuming_other_results_negative():
    sample, frames, image, text = inputs()
    result = grade(sample, frames, image, text)
    assert len(result["results"]) == 96
    assert result["summary"]["all"]["target_hits"] == {
        "1": 96, "5": 96, "10": 96, "30": 96
    }
    assert result["summary"]["all"]["mrr"] == 1.0
    assert result["summary"]["png"]["queries"] == 32
    assert result["summary"]["webm"]["queries"] == 32


def test_multiframe_uses_best_frame_score_per_sticker():
    sample, frames, image, text = inputs()
    frames["frames"][0]["frames"].append({"path":"0/frame_001.png"})
    # Add second frame: only that one matches target 0 query.
    image[0, :] = image[1, :]
    second = np.eye(48, dtype=np.float32)[0:1]
    image = np.concatenate([image[:1], second, image[1:]], axis=0)
    grade_result = grade(sample, frames, image, text)
    assert grade_result["results"][0]["target_rank"] == 1


@pytest.mark.parametrize("problem", ["bad_dim", "zero", "nan", "wrong_order"])
def test_fail_closed_on_incompatible_inputs(problem):
    sample, frames, image, text = inputs()
    if problem == "bad_dim":
        text = text[:, :32]
    if problem == "zero":
        image[0] *= 0
    if problem == "nan":
        text[0, 0] = np.nan
    if problem == "wrong_order":
        frames["frames"][0]["sticker_id"] = "another"
    with pytest.raises(ValueError):
        grade(sample, frames, image, text)
