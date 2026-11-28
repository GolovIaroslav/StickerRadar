from __future__ import annotations

import numpy as np
import pytest


def _meta(mid: int, pack: str) -> dict[str, object]:
    return {
        "tg_document_id": f"doc-{mid}",
        "media_kind": "sticker",
        "sticker_format": "static",
        "local_path": f"/tmp/{mid}.webp",
        "bot_file_id": None,
        "bot_send_method": None,
        "bot_cache_status": "missing",
        "set_short_name": pack,
        "set_title": pack,
        "emoji": None,
        "is_favorite": 0,
        "is_recent": 0,
        "is_installed": 1,
        "is_saved_gif": 0,
    }


def test_reply_ranking_prefers_response_intent_over_visual_duplicate(monkeypatch):
    from app import replies, search

    # item 1 is visually identical to the inbound protest image; item 2 is the
    # confident/sarcastic reaction intent. A reply search must pick 2 first.
    cache = search._EmbedCache(
        count=3,
        text_count=0,
        media_ids=[1, 2, 3],
        vecs=np.array([[1.0, 0.0], [0.25, 0.97], [0.2, 0.8]], dtype=np.float32),
        text_media_ids=[],
        text_vecs=np.empty((0, 0), dtype=np.float32),
        meta={1: _meta(1, "same-source"), 2: _meta(2, "replies"), 3: _meta(3, "other")},
    )

    class FakeEmbedder:
        model_name = "test"

        def embed_texts(self, texts):
            vectors = []
            for text in texts:
                if "уверенная победа" in text:
                    vectors.append([0.0, 1.0])
                elif "протест" in text:
                    vectors.append([1.0, 0.0])
                else:
                    vectors.append([0.0, 0.5])
            return np.array(vectors, dtype=np.float32)

        def embed_text(self, text):
            return self.embed_texts([text])[0]

    monkeypatch.setattr(replies, "_get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(replies, "_load", lambda _: cache)

    results = replies.rank_reply_candidates(
        image_vectors=[np.array([1.0, 0.0], dtype=np.float32)],
        ocr_text="протестую",
        top_k=2,
    )

    assert [item.media_id for item in results] == [2, 3]


def test_reply_ranking_keeps_one_result_per_pack(monkeypatch):
    from app import replies, search

    cache = search._EmbedCache(
        count=3,
        text_count=0,
        media_ids=[1, 2, 3],
        vecs=np.array([[0.0, 0.99], [0.0, 0.98], [0.0, 0.97]], dtype=np.float32),
        text_media_ids=[],
        text_vecs=np.empty((0, 0), dtype=np.float32),
        meta={1: _meta(1, "one-pack"), 2: _meta(2, "one-pack"), 3: _meta(3, "second-pack")},
    )

    class FakeEmbedder:
        model_name = "test"
        def embed_texts(self, texts):
            return np.array([[0.0, 1.0] for _ in texts], dtype=np.float32)

    monkeypatch.setattr(replies, "_get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(replies, "_load", lambda _: cache)

    results = replies.rank_reply_candidates(
        image_vectors=[np.array([1.0, 0.0], dtype=np.float32)], ocr_text="", top_k=10
    )

    assert [item.media_id for item in results] == [1, 3]



def test_reply_dialogue_signal_rewards_answer_not_repeated_or_unrelated_text():
    from app.replies import _dialogue_context_bonus

    assert _dialogue_context_bonus(
        "мне плохо", "те плохо ебнись об стенку и станет хорошо"
    ) > 0.10
    assert _dialogue_context_bonus(
        "я устал", "ты устал? иди лучше отдохни"
    ) > 0.10
    assert _dialogue_context_bonus("мне плохо", "мне плохо") == 0
    assert _dialogue_context_bonus("мне плохо", "девушка плохо закрыла дверь") == 0
    assert _dialogue_context_bonus("мне плохо", "ты плохошутишь одумайся") == 0
    assert _dialogue_context_bonus("WHY ARE YOU WHITE", "I am white") == 0
    assert _dialogue_context_bonus(
        "MHe ПЛОХО 2", "те плохо ебнись об стенку и станет хорошо"
    ) > 0.10
    assert _dialogue_context_bonus(
        "mhe english only", "you said english only"
    ) == 0
    assert _dialogue_context_bonus(
        "bot плохо", "вот плохо тебе"
    ) == 0
    assert _dialogue_context_bonus(
        "bac плохо", "вас плохо тебе"
    ) == 0


@pytest.mark.parametrize("incoming", ["мне плохо", "MHe ПЛОХО 2"])
def test_reply_context_reorders_direct_answer_ahead_of_generic_reaction(monkeypatch, incoming):
    from app import replies, search

    meta = {
        1: {**_meta(1, "generic"), "ocr_text": "прикольно"},
        2: {**_meta(2, "response"), "ocr_text": "те плохо? поправляйся, дуралей"},
        3: {**_meta(3, "duplicate"), "ocr_text": "мне плохо"},
    }
    cache = search._EmbedCache(
        count=3, text_count=0,
        media_ids=[1, 2, 3],
        vecs=np.array([[0.1, 0.99], [0.2, 0.96], [1.0, 0.0]], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32), meta=meta,
    )

    class FakeEmbedder:
        model_name = "test"

        def embed_texts(self, prompts):
            return np.array(
                [[1.0, 0.0] if "грусть плач" in prompt else [0.0, 1.0]
                 for prompt in prompts], dtype=np.float32,
            )

    monkeypatch.setattr(replies, "_get_embedder", FakeEmbedder)
    monkeypatch.setattr(replies, "_load", lambda _: cache)
    hits = replies.rank_reply_candidates(
        image_vectors=[np.array([1.0, 0.0], dtype=np.float32)],
        ocr_text=incoming, top_k=3,
    )
    assert [h.media_id for h in hits][:2] == [2, 1]



def test_reply_ranking_excludes_removed_media_but_keeps_favorites_and_saved_gifs(
    monkeypatch,
):
    from app import replies, search

    meta = {
        1: {**_meta(1, "removed"), "is_installed": 0},
        2: {**_meta(2, "favorite"), "is_installed": 0, "is_favorite": 1},
        3: {**_meta(3, "unsaved-gif"), "media_kind": "gif",
            "is_installed": 0, "is_saved_gif": 0},
        4: {**_meta(4, "saved-gif"), "media_kind": "gif", "is_saved_gif": 1},
        5: _meta(5, "installed"),
    }
    cache = search._EmbedCache(
        count=5, text_count=0,
        media_ids=list(meta),
        vecs=np.array([
            [0.1, 0.99], [0.1, 0.98], [0.1, 0.97],
            [0.1, 0.96], [0.1, 0.95],
        ], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=meta,
    )

    class FakeEmbedder:
        model_name = "test"

        def embed_texts(self, prompts):
            return np.array([[0.0, 1.0] for _ in prompts], dtype=np.float32)

    monkeypatch.setattr(replies, "_get_embedder", FakeEmbedder)
    monkeypatch.setattr(replies, "_load", lambda _: cache)
    candidates = replies.rank_reply_candidates(
        image_vectors=[np.array([1.0, 0.0], dtype=np.float32)],
        ocr_text="", top_k=10,
    )
    assert {item.media_id for item in candidates} == {2, 4, 5}
    assert all(item.media_id not in (1, 3) for item in candidates)



@pytest.mark.parametrize(
    ("ocr_text", "intent"),
    [
        ("", None),
        ("   ", {"retrieval_queries": ["сильная ответочка"], "desired_reply_role": "sarcasm"}),
    ],
)
def test_reply_ranking_abstains_when_no_inbound_media_signal(
    monkeypatch, ocr_text, intent,
):
    from app import replies

    def unexpectedly_load_model():
        raise AssertionError("Must not load an embedder without input evidence")

    monkeypatch.setattr(replies, "_get_embedder", unexpectedly_load_model)
    assert replies.rank_reply_candidates(
        image_vectors=[], ocr_text=ocr_text, intent=intent, top_k=10
    ) == []
