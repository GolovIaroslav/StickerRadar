from __future__ import annotations

import numpy as np
import pytest


def _setup_multimodal_scores(monkeypatch, *, image_scores, captions=None, text_scores=None):
    from app import config, search

    captions = captions or {}
    text_scores = text_scores if text_scores is not None else [0.30, 0.95, 0.92]
    metadata = {
        mid: {
            "tg_document_id": str(mid),
            "media_kind": "sticker", "sticker_format": "static",
            "local_path": None, "bot_file_id": None,
            "bot_send_method": None, "bot_cache_status": "missing",
            "set_short_name": f"unique-{mid}", "set_title": None,
            "emoji": None, "is_favorite": False, "is_recent": False,
            "ocr_text": captions.get(mid, ""),
        }
        for mid in (1, 2, 3)
    }
    image_cache = search._EmbedCache(
        count=3, text_count=0, media_ids=[1, 2, 3],
        vecs=np.array([[score, 0.0] for score in image_scores], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta=metadata,
    )
    text_cache = search._EmbedCache(
        count=0, text_count=3, media_ids=[],
        vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=[1, 2, 3],
        text_vecs=np.array([[score, 0.0] for score in text_scores], dtype=np.float32),
        meta=metadata,
    )

    class FakeImage:
        model_name = "google/embeddinggemma-2-gguf"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    class FakeQwen:
        def model_id(self):
            return "qwen3-embedding-0.6b-q8"

        def embed_text(self, _query, *, is_query):
            assert is_query
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", FakeImage)
    monkeypatch.setattr(search, "_get_text_embedder", FakeQwen)
    monkeypatch.setattr(
        search, "_load",
        lambda model: image_cache if model == FakeImage.model_name else text_cache,
    )
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_args, **_kwargs: [])


def test_reliable_visual_winner_is_not_erased_by_unrelated_ocr_semantics(monkeypatch):
    from app import search

    _setup_multimodal_scores(monkeypatch, image_scores=[0.81, 0.70, 0.68])
    result = search.search("a sleepy fox just woke up", top_k=3)
    assert result[0].media_id == 1


def test_weak_visual_margin_does_not_override_better_text_semantics(monkeypatch):
    from app import search

    _setup_multimodal_scores(monkeypatch, image_scores=[0.74, 0.73, 0.72])
    result = search.search("something with a subtle meaning", top_k=3)
    assert result[0].media_id == 2


def test_exact_ocr_caption_still_outweighs_visual_confidence(monkeypatch):
    from app import search

    query = "a sleepy fox just woke up"
    _setup_multimodal_scores(
        monkeypatch, image_scores=[0.81, 0.70, 0.68],
        captions={2: query},
    )
    result = search.search(query, top_k=3)
    assert result[0].media_id == 2


def test_short_exact_ocr_word_is_not_overridden_by_visual_winner(monkeypatch):
    from app import search

    _setup_multimodal_scores(
        monkeypatch, image_scores=[0.81, 0.70, 0.68],
        captions={2: "fox"},
    )
    result = search.search("fox", top_k=3)
    assert result[0].media_id == 2


@pytest.mark.parametrize("media_kind", [None, "sticker"])
def test_weak_text_similarity_preserves_strong_visual_sticker_rank(monkeypatch, media_kind):
    from app import search

    _setup_multimodal_scores(
        monkeypatch, image_scores=[0.77, 0.75, 0.73],
        text_scores=[0.46, 0.52, 0.50],
    )
    hits = search.search("sleepy orange cat staring into a camera", top_k=3, media_kind=media_kind)
    assert hits[0].media_id == 1


@pytest.mark.parametrize("media_kind", [None, "sticker"])
def test_weak_image_similarity_preserves_text_paraphrase_rank(monkeypatch, media_kind):
    from app import search

    _setup_multimodal_scores(
        monkeypatch, image_scores=[0.66, 0.64, 0.63],
        text_scores=[0.46, 0.52, 0.50],
    )
    hits = search.search("warning about talking to people online", top_k=3, media_kind=media_kind)
    assert hits[0].media_id == 2


@pytest.mark.parametrize("media_kind", [None, "sticker"])
def test_low_confidence_qwen_never_overrides_literal_ocr(monkeypatch, media_kind):
    from app import search

    query = "sleepy orange cat staring into a camera"
    _setup_multimodal_scores(
        monkeypatch, image_scores=[0.77, 0.75, 0.73],
        text_scores=[0.46, 0.52, 0.50],
        captions={2: query},
    )
    hits = search.search(query, top_k=3, media_kind=media_kind)
    assert hits[0].media_id == 2

@pytest.mark.parametrize("media_kind", [None, "sticker"])
def test_borderline_visual_sticker_can_beat_weak_ocr_semantics(monkeypatch, media_kind):
    from app import search

    # Recorded visual winner ~0.692, while Qwen OCR is unrelated (<0.50).
    _setup_multimodal_scores(
        monkeypatch,
        image_scores=[0.692, 0.684, 0.672],
        text_scores=[0.334, 0.499, 0.443],
    )
    hits = search.search(
        "tell a bragging guy to get out", top_k=3, media_kind=media_kind,
    )
    assert hits and hits[0].media_id == 1


@pytest.mark.parametrize("media_kind", [None, "sticker"])
def test_unconvincing_visual_sticker_keeps_better_ocr_semantics(monkeypatch, media_kind):
    from app import search

    _setup_multimodal_scores(
        monkeypatch,
        image_scores=[0.686, 0.682, 0.671],
        text_scores=[0.334, 0.499, 0.443],
    )
    hits = search.search(
        "tell a bragging guy to get out", top_k=3, media_kind=media_kind,
    )
    assert hits and hits[0].media_id == 2



@pytest.mark.parametrize("media_kind", [None, "sticker"])
def test_two_word_visual_query_preserves_clear_image_winner(monkeypatch, media_kind):
    from app import search

    _setup_multimodal_scores(
        monkeypatch,
        image_scores=[0.77, 0.75, 0.73],
        text_scores=[0.334, 0.499, 0.443],
    )
    hits = search.search("bodybuilder meme", top_k=3, media_kind=media_kind)
    assert hits[0].media_id == 1



def test_bounded_shadow_ocr_recovers_visually_strong_misread_caption(monkeypatch):
    from app import search

    _setup_multimodal_scores(
        monkeypatch,
        image_scores=[0.783, 0.777, 0.66],
        text_scores=[0.765, 0.435, 0.60],
        captions={1: "мне плохо", 2: "мh шлохо", 3: "другая картинка"},
    )
    called = []

    def shadow(ids):
        called.append(ids)
        return {2: "MHe ПЛОХО 2"}

    monkeypatch.setattr(search, "_shadow_ocr_for_visual_candidates", shadow, raising=False)
    results = search.search("мне плохо", top_k=3)
    assert [r.media_id for r in results][:2] == [1, 2]
    assert called and 2 in called[0]


def test_shadow_ocr_does_not_promote_unrelated_visual_media(monkeypatch):
    from app import search

    _setup_multimodal_scores(
        monkeypatch,
        image_scores=[0.783, 0.777, 0.66],
        text_scores=[0.765, 0.435, 0.60],
        captions={1: "белая кошка", 2: "мh шлохо", 3: "другая картинка"},
    )
    original = [r.media_id for r in search.search("белая кошка", top_k=3)]
    monkeypatch.setattr(
        search, "_shadow_ocr_for_visual_candidates",
        lambda ids: {2: "MHe ПЛОХО 2"}, raising=False,
    )
    assert [r.media_id for r in search.search("белая кошка", top_k=3)] == original
