"""Verify local llama.cpp/Qwen3 embedding identity before a frozen experiment.

llama.cpp documents model_path in GET /props and the loaded model ID in
GET /v1/models:
https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

This strict single-model verifier does not support router aliases. It never
contacts external hosts, changes server settings, or downloads models.
"""
from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file

DIM = 1024


def check_metadata(props: dict, models: dict, expected: Path) -> dict:
    wanted = expected.expanduser().resolve()
    if not wanted.is_file() or not wanted.is_absolute():
        raise ValueError("Expected local Qwen model file is missing")
    model_path = props.get("model_path")
    if not isinstance(model_path, str) or not Path(model_path).is_absolute():
        raise ValueError("Local server did not report an absolute model_path")
    reported = Path(model_path).expanduser().resolve()
    if reported != wanted:
        raise ValueError("Local embedding server is running a different model path")
    loaded = models.get("data")
    if not isinstance(loaded, list) or len(loaded) != 1:
        raise ValueError("Expected one local embedding model")
    if loaded[0].get("id") != str(wanted):
        raise ValueError("llama.cpp /v1/models identity differs from configured model")
    return {
        "model_sha256": hash_file(wanted),
        "model_size_bytes": wanted.stat().st_size,
        "model_basename": wanted.name,
        "server_build_info": props.get("build_info"),
        "server_model_id_matches": True,
    }


def check_embedding(vector, *, expected_dim: int = DIM) -> None:
    values = list(vector)
    if len(values) != expected_dim:
        raise ValueError(f"Qwen3 embeddings must have dimension {expected_dim}")
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("Non-finite Qwen3 text embedding")
    length = sum(float(v) * float(v) for v in values)
    if abs(length - 1.0) > 1e-3:
        raise ValueError("Text embedding is not unit normalized")


def verify_text_model(embedding_client, *, model_path: Path,
                      port: int, query_prefix: str) -> dict:
    if not 1024 <= port <= 65535:
        raise ValueError("Invalid local inference port")
    if not query_prefix.startswith("Instruct: ") or "\nQuery:" not in query_prefix:
        raise ValueError("Qwen instruction/query prefix was removed")
    # A single ordinary document embed starts the isolated client if necessary.
    probe = embedding_client.embed_texts(
        ["StickerRadar local embedding contract probe"], is_query=False
    )
    if not isinstance(probe, list) or len(probe) != 1:
        raise ValueError("Local text embedding probe returned wrong batch shape")
    check_embedding(probe[0])
    base = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(f"{base}/props", timeout=5) as response:
        props = json.load(response)
    with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as response:
        models = json.load(response)
    report = check_metadata(props, models, model_path)
    report.update({
        "model_dimension": DIM,
        "document_probe_sha256": hashlib.sha256(
            b"".join(float(v).hex().encode() + b";" for v in probe[0])
        ).hexdigest(),
        "query_prefix_sha256": hashlib.sha256(query_prefix.encode()).hexdigest(),
        "api_checks": ["/props", "/v1/models"],
    })
    return report
