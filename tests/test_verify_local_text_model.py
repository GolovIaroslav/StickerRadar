"""The model server must identify the configured GGUF, not merely be healthy."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest

from scripts.verify_local_text_model import (
    check_embedding,
    check_metadata,
    verify_text_model,
)


def test_frozen_model_metadata_requires_matching_path_and_model_id(tmp_path):
    model = tmp_path / "qwen-q8.gguf"
    model.write_bytes(b"synthetic gguf fixture")
    props = {"model_path": str(model), "build_info": "fake-build"}
    models = {"data": [{"id": str(model)}]}
    valid = check_metadata(props, models, model)
    assert valid["model_size_bytes"] == len(b"synthetic gguf fixture")
    assert valid["server_model_id_matches"] is True

    with pytest.raises(ValueError, match="different model path"):
        check_metadata({**props, "model_path": str(tmp_path / "other.gguf")}, models, model)
    with pytest.raises(ValueError, match="identity differs"):
        check_metadata(props, {"data": [{"id": "/wrong.gguf"}]}, model)
    with pytest.raises(ValueError, match="one local"):
        check_metadata(props, {"data": []}, model)
    with pytest.raises(ValueError, match="absolute"):
        check_metadata({"model_path": "relative.gguf"}, models, model)


def test_normalization_and_dimension_validation():
    unit = np.zeros(1024, dtype=np.float32)
    unit[0] = 1
    check_embedding(unit)
    with pytest.raises(ValueError, match="dimension"):
        check_embedding(unit[:768])
    with pytest.raises(ValueError, match="normalized"):
        check_embedding(unit * 2)
    unit[4] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        check_embedding(unit)


def test_loopback_props_validation_without_real_server(tmp_path, monkeypatch):
    model = tmp_path / "qwen-q8.gguf"
    model.write_bytes(b"model")
    attrs = {"model_path": str(model), "build_info": "local"}
    models = {"data": [{"id": str(model)}]}
    calls = []
    def fake_urlopen(url, timeout):
        assert url.startswith("http://127.0.0.1:8123/")
        assert timeout == 5
        calls.append(url.rsplit("/", 1)[-1])
        payload = attrs if url.endswith("/props") else models
        return io.BytesIO(json.dumps(payload).encode())
    class Embedder:
        def embed_texts(self, texts, *, is_query):
            assert texts == ["StickerRadar local embedding contract probe"]
            assert is_query is False
            v = np.zeros(1024, dtype=np.float32)
            v[0] = 1
            return [v]
    monkeypatch.setattr(
        "scripts.verify_local_text_model.urllib.request.urlopen", fake_urlopen
    )
    manifest = verify_text_model(
        Embedder(), model_path=model, port=8123,
        query_prefix="Instruct: retrieve matching caption\nQuery: "
    )
    assert calls == ["props", "models"]
    assert manifest["model_dimension"] == 1024
    assert manifest["server_model_id_matches"]
    assert len(manifest["document_probe_sha256"]) == 64


def test_requires_instruction_aware_query_prefix(tmp_path):
    class NotCalled:
        def embed_texts(self, texts, *, is_query):
            raise AssertionError("Invalid prefix must fail before inference")
    with pytest.raises(ValueError, match="instruction/query prefix"):
        verify_text_model(
            NotCalled(), model_path=tmp_path / "missing.gguf",
            port=8123, query_prefix="Query: unrelated"
        )
