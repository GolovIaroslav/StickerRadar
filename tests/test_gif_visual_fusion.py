from __future__ import annotations

import numpy as np


def test_gif_visual_rank_overrides_weak_ocr_semantics_but_not_exact_caption(monkeypatch):
    from app import config, search

    def media(mid):
        return {
            "tg_document_id": str(mid), "media_kind": "gif", "sticker_format": None,
            "local_path": None, "bot_file_id": None, "bot_send_method": None,
            "bot_cache_status": "missing", "set_short_name": None,
            "set_title": None, "emoji": None, "is_favorite": False,
            "is_recent": False, "ocr_text": "",
        }

    meta = {1: media(1), 2: media(2)}
    image_cache = search._EmbedCache(
        count=2, text_count=0, media_ids=[1, 2],
        vecs=np.array([[0.735, 0], [0.702, 0]], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32), meta=meta,
    )
    text_cache = search._EmbedCache(
        count=0, text_count=2, media_ids=[], vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=[1, 2],
        text_vecs=np.array([[0.35, 0], [0.95, 0]], dtype=np.float32), meta=meta,
    )

    class FakeImage:
        model_name = "google/embeddinggemma-2-gguf"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    class FakeText:
        def model_id(self):
            return "qwen-test"

        def embed_text(self, _query, *, is_query):
            assert is_query
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", FakeImage)
    monkeypatch.setattr(search, "_get_text_embedder", FakeText)
    monkeypatch.setattr(
        search, "_load",
        lambda model: image_cache if model == FakeImage.model_name else text_cache,
    )
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])

    query = "white fluffy cat"
    assert search.search(query, top_k=2, media_kind="gif")[0].media_id == 1
    meta[2]["ocr_text"] = query
    assert search.search(query, top_k=2, media_kind="gif")[0].media_id == 2
