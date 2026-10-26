from __future__ import annotations

import sys

import numpy as np
import pytest
from PIL import Image


def test_image_backend_sends_nested_multimodal_payload(monkeypatch):
    from app import gguf_embed

    backend = object.__new__(gguf_embed.GGUFBackend)
    monkeypatch.setattr(backend, "_start", lambda: None)
    requests = []

    def fake_request(endpoint, payload, timeout=30):
        requests.append((endpoint, payload))
        return {"data": [
            {"index": i, "embedding": [3.0, 4.0] + [0.0] * 766}
            for i in range(len(payload["input"]))
        ]}

    monkeypatch.setattr(backend, "_request", fake_request)
    image = Image.new("RGBA", (64, 64), (0, 100, 220, 128))
    result = backend.encode_images([image])

    assert result.shape == (1, 768)
    assert np.isclose(np.linalg.norm(result[0]), 1.0)
    item = requests[0][1]["input"][0]
    assert item["content"][0]["type"] == "image_url"
    assert item["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_gguf_text_uses_asymmetric_retrieval_prefix(monkeypatch):
    from app import gguf_embed

    backend = object.__new__(gguf_embed.GGUFBackend)
    monkeypatch.setattr(backend, "_start", lambda: None)
    seen = []

    def fake_request(_path, body, timeout=30):
        seen.extend(body["input"])
        return {"data": [
            {"index": i, "embedding": [1.0] + [0.0] * 767}
            for i in range(len(body["input"]))
        ]}

    monkeypatch.setattr(backend, "_request", fake_request)
    vecs = backend.encode_text(["помогите", "sad"])
    assert vecs.shape == (2, 768)
    assert seen == [
        "task: search result | query: помогите",
        "task: search result | query: sad",
    ]


def test_document_caption_uses_document_instruction(monkeypatch):
    from app import gguf_embed

    backend = object.__new__(gguf_embed.GGUFBackend)
    monkeypatch.setattr(backend, "_start", lambda: None)
    inputs = []

    def fake_request(_path, body, timeout=30):
        inputs.extend(body["input"])
        return {"data": [
            {"index": i, "embedding": [1.0] + [0.0] * 767}
            for i in range(len(body["input"]))
        ]}

    monkeypatch.setattr(backend, "_request", fake_request)
    vecs = backend.encode_document_text(["надпись на стикере"])
    assert vecs.shape == (1, 768)
    assert inputs == ["title: none | text: надпись на стикере"]


def test_long_ocr_caption_is_chunked_and_returns_one_vector_per_document(monkeypatch):
    from app import gguf_embed

    backend = object.__new__(gguf_embed.GGUFBackend)
    monkeypatch.setattr(backend, "_start", lambda: None)
    calls = []

    def fake_request(_path, body, timeout=30):
        inputs = body["input"]
        calls.extend(inputs)
        # The local llama.cpp encoder rejects long OCR captions with HTTP 500.
        if any(len(value) > 510 for value in inputs):
            raise ValueError("long text rejected by embedding server")
        return {"data": [
            {"index": index, "embedding": [1.0, 0.5] + [0.0] * 766}
            for index, _value in enumerate(inputs)
        ]}

    monkeypatch.setattr(backend, "_request", fake_request)
    long_caption = "Надпись на картинке. " * 75
    encoded = backend.encode_document_text(["короткий текст", long_caption])
    assert encoded.shape == (2, 768)
    assert np.allclose(np.linalg.norm(encoded, axis=1), 1.0)
    assert calls[0] == "title: none | text: короткий текст"
    assert len(calls) >= 5
    assert "".join(value.split("title: none | text: ", 1)[1] for value in calls[1:])


def test_transparent_sticker_alpha_reaches_gemma_backend(monkeypatch, tmp_path):
    from app import config, embeddings

    image = tmp_path / "transparent.webp"
    Image.new("RGBA", (20, 20), (40, 80, 200, 0)).save(image)
    observed = []

    class CaptureBackend:
        def encode_images(self, images):
            observed.extend((item.mode, item.getpixel((0, 0))[3]) for item in images)
            return np.array([[1.0, 0.0]] * len(images), dtype=np.float32)

    monkeypatch.setattr(config, "MODEL_NAME", "google/embeddinggemma-2-gguf")
    embedder = embeddings.Embedder()
    monkeypatch.setattr(embedder, "_get", lambda: CaptureBackend())
    assert embedder.embed_image(image).tolist() == [1.0, 0.0]
    assert len(embedder.embed_images([image])) == 1
    assert observed == [("RGBA", 0), ("RGBA", 0)]


def test_embedder_uses_document_method_when_supported(monkeypatch):
    from app import embeddings

    calls = []

    class FakeBackend:
        def encode_text(self, texts):
            calls.append(("query", texts))
            return np.array([[1.0, 0.0]], dtype=np.float32)

        def encode_document_text(self, texts):
            calls.append(("document", texts))
            return np.array([[0.0, 1.0]], dtype=np.float32)

    embedder = embeddings.Embedder()
    monkeypatch.setattr(embedder, "_get", lambda: FakeBackend())
    assert embedder.embed_text("sad").tolist() == [1.0, 0.0]
    assert embedder.embed_document_text("sad").tolist() == [0.0, 1.0]
    assert calls == [("query", ["sad"]), ("document", ["sad"])]


def test_gguf_mode_does_not_require_torch(monkeypatch):
    from app import config, embeddings, gguf_embed

    class FakeBackend:
        def encode_text(self, texts):
            return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

        def close(self):
            pass

    monkeypatch.setattr(config, "MODEL_NAME", "google/embeddinggemma-2-gguf")
    monkeypatch.setattr(gguf_embed, "GGUFBackend", FakeBackend)
    monkeypatch.setitem(sys.modules, "torch", None)
    embedder = embeddings.Embedder()
    assert embedder.embed_text("hello").tolist() == [1.0, 0.0]
    assert embedder.unload()


def test_gguf_model_requires_explicit_local_artifacts(monkeypatch, tmp_path):
    from app import config, gguf_embed
    from app.errors import ModelNotInstalled

    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    for name in ("GEMMA2_GGUF_MODEL", "GEMMA2_GGUF_MMPROJ", "GEMMA2_LLAMA_SERVER"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ModelNotInstalled, match="artifact missing"):
        gguf_embed.GGUFBackend()


def test_gguf_backends_use_independent_ports_by_default(monkeypatch, tmp_path):
    from app import config, gguf_embed

    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    model_dir = config.MODEL_ROOT / "embeddinggemma-2"
    binary_dir = config.DATA_DIR / "runtimes" / "llama-b11827"
    model_dir.mkdir(parents=True)
    binary_dir.mkdir(parents=True)
    (model_dir / "embeddinggemma-2-UD-Q6_K_XL.gguf").write_bytes(b"GGUF")
    (model_dir / "mmproj-Q8_0.gguf").write_bytes(b"GGUF")
    (binary_dir / "llama-server").write_bytes(b"local")
    for key in (
        "GEMMA2_GGUF_MODEL", "GEMMA2_GGUF_MMPROJ",
        "GEMMA2_LLAMA_SERVER", "GEMMA2_SERVER_PORT",
    ):
        monkeypatch.delenv(key, raising=False)

    ports = iter([31001, 31002])
    monkeypatch.setattr(gguf_embed, "_free_loopback_port", lambda: next(ports))
    first = gguf_embed.GGUFBackend()
    second = gguf_embed.GGUFBackend()
    assert first._port != second._port
    assert (first._port, second._port) == (31001, 31002)

    monkeypatch.setenv("GEMMA2_SERVER_PORT", "19994")
    explicit = gguf_embed.GGUFBackend()
    assert explicit._port == 19994
