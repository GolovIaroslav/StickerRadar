"""Gate decision uses only query embeddings and media-kind, never target identity."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scripts.eval_intent_gate import (
    TEXT_PROTOTYPES,
    VISUAL_PROTOTYPES,
    combine,
    compute_scores,
    select_route,
)


def test_guarded_gate_default_abstains_on_tie_and_gif():
    assert select_route(.5, .5, 0, "sticker", skip_gifs=False) == "original"
    assert select_route(.6, .5, .03, "sticker", skip_gifs=False) == "rrf_translated_100"
    assert select_route(.6, .5, .03, "gif", skip_gifs=True) == "original"
    assert select_route(.6, .5, .03, "gif", skip_gifs=False) == "rrf_translated_100"


@pytest.mark.parametrize("scores", [
    (float("nan"), 0, 0), (0, float("inf"), 0), (.3, .2, -1),
])
def test_gate_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        select_route(*scores, "sticker", skip_gifs=False)


def test_scores_use_only_unprefixed_text_and_expected_shape():
    observed = []
    def fake_embedding(texts, *, is_query):
        observed.extend(texts)
        assert is_query is False
        x = np.zeros((len(texts), 1024), dtype=np.float32)
        x[:len(TEXT_PROTOTYPES), 0] = 1
        x[len(TEXT_PROTOTYPES):len(TEXT_PROTOTYPES) + len(VISUAL_PROTOTYPES), 1] = 1
        x[len(TEXT_PROTOTYPES) + len(VISUAL_PROTOTYPES), 0] = 1
        x[len(TEXT_PROTOTYPES) + len(VISUAL_PROTOTYPES) + 1, 1] = 1
        return x
    entries = [{"query": "say hello"}, {"query": "blue cat with tail"}]
    scores = compute_scores(entries, fake_embedding)
    assert len(observed) == len(TEXT_PROTOTYPES) + len(VISUAL_PROTOTYPES) + 2
    assert scores[0]["text_score"] == 1
    assert scores[0]["visual_score"] == 0
    assert scores[1]["text_score"] == 0
    assert scores[1]["visual_score"] == 1


def test_gate_does_not_depend_on_positive_target_ids_or_ranks():
    base = {
        "corpus": "test", "media_kind": "sticker", "query": "say something",
        "id": 1, "ranks": {"original": 5, "rrf_translated_100": 2},
    }
    copy = deepcopy(base)
    copy["id"] = 987654
    copy["ranks"] = {"original": 1, "rrf_translated_100": None}
    score = {"text_score": .7, "visual_score": .3}
    result = combine([base, copy], [score, score], margin=.03, skip_gifs=True)
    assert [r["route"] for r in result["rows"]] == [
        "rrf_translated_100", "rrf_translated_100",
    ]
    assert result["by_corpus"]["test"]["gated"]["hit@5"] == 1
    assert result["by_corpus"]["test"]["translated_routes"] == 2


def test_visual_query_preserves_original_result():
    entry = {"corpus": "visual", "media_kind": "sticker", "query": "cat sleeping",
             "id": 3, "ranks": {"original": 1, "rrf_translated_100": 39}}
    rows = combine([entry], [{"text_score": .22, "visual_score": .9}],
                   margin=.03, skip_gifs=False)["rows"]
    assert rows[0]["new_rank"] == 1
    assert rows[0]["route"] == "original"


def test_optional_second_gif_corpus_routes_as_gif(tmp_path):
    import json

    from scripts.eval_intent_gate import read_existing

    file = tmp_path / "gif_extra.json"
    file.write_text(json.dumps({
        "queries": [{"id": 9, "en_query": "a dog spinning",
                     "ranks": {"original": 1, "rrf_translated_100": 5}}]
    }), encoding="utf-8")
    result = read_existing({"extra_gif": file})
    assert len(result) == 1
    assert result[0]["media_kind"] == "gif"
    assert result[0]["query"] == "a dog spinning"


def test_default_mixed_does_not_consult_target_media_kind(tmp_path):
    import json

    from scripts.eval_intent_gate import read_existing

    path = tmp_path / "cached.json"
    payload = {
        "mode": "offline-mixed-English-1-queries", "active_only": True,
        "queries": [{"id": 29, "en_query": "a red bird flying",
                     "ranks": {"original": 1, "rrf_translated_100": 12},
                     "top5": {"original": [30]}}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert read_existing({"extra_gif": path}, default_mixed=True)[0]["media_kind"] == "mixed"
    path.write_text(json.dumps({**payload, "active_only": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed router"):
        read_existing({"extra_gif": path}, default_mixed=True)


def test_strong_original_gif_winner_vetoes_bilingual_expansion():
    assert select_route(.72, .44, .03, "mixed", skip_gifs=False,
                        first_result_kind="gif", veto_top_gif=True) == "original"
    assert select_route(.72, .44, .03, "mixed", skip_gifs=False,
                        first_result_kind="sticker",
                        veto_top_gif=True) == "rrf_translated_100"
    assert select_route(.72, .44, .03, "mixed", skip_gifs=False,
                        first_result_kind="gif",
                        veto_top_gif=False) == "rrf_translated_100"

def test_veto_uses_first_retrieved_gif_not_ground_truth_target(tmp_path):
    import sqlite3

    from scripts.eval_intent_gate import annotate_first_result_kind

    db_path = tmp_path / "snapshot.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE media_items(id INTEGER PRIMARY KEY, media_kind TEXT)")
        conn.executemany("INSERT INTO media_items VALUES (?,?)",
                         [(1, "sticker"), (2, "gif"), (3, "sticker")])
    inputs = [
        {"id": 1, "media_kind": "mixed", "original_first_id": 2},
        {"id": 2, "media_kind": "mixed", "original_first_id": 3},
    ]
    annotate_first_result_kind(inputs, db_path)
    assert [row["original_first_kind"] for row in inputs] == ["gif", "sticker"]
