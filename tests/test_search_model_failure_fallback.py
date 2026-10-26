from __future__ import annotations

import numpy as np
import pytest


def _media(mid: int, kind: str) -> dict:
    return {
        "tg_document_id": str(mid), "media_kind": kind,
        "sticker_format": "static" if kind == "sticker" else None,
        "local_path": None, "bot_file_id": None,
        "bot_send_method": None, "bot_cache_status": "missing",
        "set_short_name": None, "set_title": None, "emoji": None,
        "is_favorite": False, "is_recent": False, "ocr_text": "",
    }


@pytest.mark.parametrize("error_type", [OSError, RuntimeError])
def test_missing_image_runtime_uses_qwen_only_gif_search(monkeypatch, error_type):
    from app import config, search

    cache = search._EmbedCache(
        count=0, text_count=1, media_ids=[],
        vecs=np.empty((0, 0), dtype=np.float32),
        text_media_ids=[2],
        text_vecs=np.array([[0.8, 0.0]], dtype=np.float32),
        meta={2: _media(2, "gif")},
    )

    def broken_image():
        raise error_type("llama-server failed to spawn")

    class Text:
        def model_id(self):
            return "qwen3-embedding-0.6b-q8"

        def embed_text(self, _query, *, is_query):
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", broken_image)
    monkeypatch.setattr(search, "_get_text_embedder", Text)
    monkeypatch.setattr(search, "_load", lambda _model: cache)
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])
    hits = search.search("sleepy white cat", top_k=5, media_kind="gif")
    assert [hit.media_id for hit in hits] == [2]


@pytest.mark.parametrize("error_type", [OSError, RuntimeError])
def test_missing_qwen_runtime_keeps_image_gif_search(monkeypatch, error_type):
    from app import config, search

    cache = search._EmbedCache(
        count=1, text_count=0, media_ids=[7],
        vecs=np.array([[0.85, 0.0]], dtype=np.float32),
        text_media_ids=[], text_vecs=np.empty((0, 0), dtype=np.float32),
        meta={7: _media(7, "gif")},
    )

    class Image:
        model_name = "google/embeddinggemma-2-gguf"

        def embed_text(self, _query):
            return np.array([1.0, 0.0], dtype=np.float32)

    def broken_qwen():
        raise error_type("Qwen server unavailable")

    monkeypatch.setattr(config, "TEXT_EMBED_ENABLED", True)
    monkeypatch.setattr(search, "_get_embedder", Image)
    monkeypatch.setattr(search, "_get_text_embedder", broken_qwen)
    monkeypatch.setattr(search, "_load", lambda _model: cache)
    monkeypatch.setattr(search, "_ocr_fts_ranked_ids", lambda *_a, **_k: [])
    monkeypatch.setattr(search, "_fts_ranked_ids", lambda *_a, **_k: [])
    hits = search.search("sleepy white cat", top_k=5, media_kind="gif")
    assert [hit.media_id for hit in hits] == [7]
