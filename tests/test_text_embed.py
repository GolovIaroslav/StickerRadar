from __future__ import annotations

import json

import numpy as np


class _Response:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self._body


def test_text_embedder_prefixes_queries_batches_and_normalizes(monkeypatch, tmp_path):
    from app import text_embed

    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_BACKEND", "llamacpp")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_QUERY_PREFIX", "Q\\n")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_SERVER_AUTOSTART", False)
    model_file = tmp_path / "qwen.gguf"
    model_file.write_bytes(b"fixture")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_MODEL_PATH", str(model_file))
    requests: list[dict] = []

    def fake_urlopen(request, timeout):
        if request.full_url.endswith("/health"):
            return _Response({"status": "ok"})
        if request.full_url.endswith("/props"):
            return _Response({"model_path": str(model_file)})
        payload = json.loads(request.data)
        requests.append(payload)
        return _Response({
            "data": [
                {"index": index, "embedding": [3.0, 4.0]}
                for index, _ in enumerate(payload["input"])
            ]
        })

    monkeypatch.setattr(text_embed.urllib.request, "urlopen", fake_urlopen)
    embedder = text_embed.TextEmbedder()
    vectors = embedder.embed_texts([str(i) for i in range(33)], is_query=True)

    assert len(requests) == 2
    assert requests[0]["input"][0] == "Q\n0"
    assert len(requests[0]["input"]) == 32
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert embedder.model_id() == "qwen3-embedding-0.6b-q8"


def test_text_embedder_reports_missing_autostart_artifacts(monkeypatch, tmp_path):
    from app import text_embed
    from app.errors import ModelNotInstalled

    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_BACKEND", "llamacpp")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_SERVER_AUTOSTART", True)
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_LLAMA_SERVER_PATH", str(tmp_path / "llama-server"))
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_MODEL_PATH", str(tmp_path / "model.gguf"))
    monkeypatch.setattr(text_embed.TextEmbedder, "_health", lambda _self: False)

    try:
        text_embed.TextEmbedder().embed_texts(["hello"], is_query=False)
    except ModelNotInstalled as exc:
        assert "python -m app model install --id text-embed:qwen3-0.6b" in str(exc)
    else:
        raise AssertionError("missing llama-server should raise ModelNotInstalled")


def test_text_embedder_restores_space_after_qwen_query_marker(monkeypatch, tmp_path):
    from app import text_embed

    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_BACKEND", "llamacpp")
    monkeypatch.setattr(
        text_embed.config,
        "TEXT_EMBED_QUERY_PREFIX",
        "Instruct: retrieve a sticker caption\\nQuery:",
    )
    model_file = tmp_path / "qwen.gguf"
    model_file.write_bytes(b"fixture")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_MODEL_PATH", str(model_file))
    requests: list[dict] = []

    def fake_urlopen(request, timeout):
        if request.full_url.endswith("/health"):
            return _Response({"status": "ok"})
        if request.full_url.endswith("/props"):
            return _Response({"model_path": str(model_file)})
        payload = json.loads(request.data)
        requests.append(payload)
        return _Response({"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    monkeypatch.setattr(text_embed.urllib.request, "urlopen", fake_urlopen)

    text_embed.TextEmbedder().embed_text("sad", is_query=True)

    assert requests[0]["input"] == ["Instruct: retrieve a sticker caption\nQuery: sad"]



def test_rejects_healthy_local_server_with_different_model(monkeypatch, tmp_path):
    import pytest

    from app import text_embed
    from app.errors import EmbedError

    desired = tmp_path / "qwen3.gguf"
    desired.write_bytes(b"expected")
    other = tmp_path / "other-embedding.gguf"
    other.write_bytes(b"other")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_BACKEND", "llamacpp")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_MODEL_PATH", str(desired))

    def server(request, timeout):
        if request.full_url.endswith("/health"):
            return _Response({"status": "ok"})
        if request.full_url.endswith("/props"):
            return _Response({"model_path": str(other)})
        raise AssertionError("Unexpected network endpoint")
    monkeypatch.setattr(text_embed.urllib.request, "urlopen", server)
    with pytest.raises(EmbedError, match="different model"):
        text_embed.TextEmbedder().embed_texts(["probe"], is_query=False)


def test_healthy_local_server_must_report_correct_model_file(monkeypatch, tmp_path):
    import pytest

    from app import text_embed
    from app.errors import EmbedError

    desired = tmp_path / "qwen3.gguf"
    desired.write_bytes(b"fixture")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_BACKEND", "llamacpp")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_MODEL_PATH", str(desired))

    def server(request, timeout):
        if request.full_url.endswith("/health"):
            return _Response({"status": "ok"})
        if request.full_url.endswith("/props"):
            return _Response({"model_path": str(desired)})
        raise AssertionError("Unexpected network endpoint")
    monkeypatch.setattr(text_embed.urllib.request, "urlopen", server)
    assert text_embed.TextEmbedder()._health() is True

    def bad_props(request, timeout):
        if request.full_url.endswith("/health"):
            return _Response({"status": "ok"})
        return _Response({})
    monkeypatch.setattr(text_embed.urllib.request, "urlopen", bad_props)
    with pytest.raises(EmbedError, match="model identity"):
        text_embed.TextEmbedder()._health()

    from app.errors import ModelNotInstalled

    monkeypatch.setattr(text_embed.urllib.request, "urlopen", server)
    desired.unlink()
    with pytest.raises(ModelNotInstalled, match="Qwen3 embedding model"):
        text_embed.TextEmbedder()._health()


def test_text_embedder_idle_seconds_and_unload(monkeypatch, tmp_path):
    from app import text_embed

    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_BACKEND", "llamacpp")
    model_file = tmp_path / "qwen.gguf"
    model_file.write_bytes(b"fixture")
    monkeypatch.setattr(text_embed.config, "TEXT_EMBED_MODEL_PATH", str(model_file))

    class _FakeProc:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    now = [100.0]
    monkeypatch.setattr(text_embed.time, "monotonic", lambda: now[0])

    embedder = text_embed.TextEmbedder()
    assert embedder.idle_seconds() == 0.0

    proc = _FakeProc()
    embedder._process = proc
    embedder._last_use = 100.0
    now[0] = 285.0
    assert embedder.idle_seconds() == 185.0

    embedder._in_flight = 1
    assert embedder.idle_seconds() == 0.0
    embedder._in_flight = 0

    assert embedder.unload() is True
    assert proc.terminated is True
    assert embedder.idle_seconds() == 0.0
    assert embedder.unload() is False


def test_idle_unload_task_unloads_text_embedder(monkeypatch):
    import asyncio

    from app import embeddings, main, search, text_embed

    monkeypatch.setattr(main.config, "MODEL_IDLE_UNLOAD_SEC", 180)

    class _DummyImageEmb:
        def idle_seconds(self):
            return 0.0

        def unload(self):
            raise AssertionError("image embedder should not unload")

    class _DummyTextEmb:
        def __init__(self):
            self.unloaded = False

        def idle_seconds(self):
            return 200.0 if not self.unloaded else 0.0

        def unload(self):
            self.unloaded = True
            return True

    text_emb = _DummyTextEmb()
    cache_cleared = {"done": False}
    monkeypatch.setattr(embeddings, "get_shared_embedder", lambda: _DummyImageEmb())
    monkeypatch.setattr(text_embed, "get_existing_shared_text_embedder", lambda: text_emb)
    monkeypatch.setattr(search, "cache_idle_seconds", lambda: 0.0 if cache_cleared["done"] else 200.0)
    monkeypatch.setattr(
        search,
        "release_idle_cache",
        lambda: (cache_cleared.__setitem__("done", True) or True),
    )

    async def fake_sleep(_sec):
        if text_emb.unloaded:
            raise asyncio.CancelledError()

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)
    asyncio.run(main._idle_unload_task())
    assert text_emb.unloaded is True
    assert cache_cleared["done"] is True
