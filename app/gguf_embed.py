"""Local-only EmbeddingGemma 2 image/text embeddings with llama.cpp GGUF.

The process owns a localhost server, uses an ephemeral API key, and never
downloads weights. All image requests use the validated multimodal input
shape rather than silently embedding an image placeholder as plain text.
"""
from __future__ import annotations

import atexit
import base64
import io
import json
import os
import secrets
import socket
import subprocess
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from app import config
from app.errors import EmbedError, ModelNotInstalled

_DIM = 768


def _free_loopback_port() -> int:
    """Select a local ephemeral port for each independently launched model."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _asset(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    p = Path(value).expanduser() if value else default
    if not p.is_absolute():
        p = config.ENV_FILE.parent / p
    return p


def _normalize(rows: list[list[float]]) -> np.ndarray:
    result = np.asarray(rows, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != _DIM:
        raise EmbedError(f"EmbeddingGemma 2 returned invalid vector shape: {result.shape}")
    if not np.isfinite(result).all():
        raise EmbedError("EmbeddingGemma 2 returned nonfinite vectors")
    length = np.linalg.norm(result, axis=1, keepdims=True)
    if np.any(length < 1e-8):
        raise EmbedError("EmbeddingGemma 2 returned zero vectors")
    return result / length


def _image_content(image: Image.Image) -> dict:
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    white.thumbnail((256, 256))
    buffer = io.BytesIO()
    white.save(buffer, format="JPEG", quality=85)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"content": [{"type": "image_url",
                          "image_url": {"url": f"data:image/jpeg;base64,{data}"}}]}


class GGUFBackend:
    """Small CPU-backed multimodal encoder with bounded batch requests."""

    def __init__(self):
        root = config.MODEL_ROOT / "embeddinggemma-2"
        self.model = _asset("GEMMA2_GGUF_MODEL", root / "embeddinggemma-2-UD-Q6_K_XL.gguf")
        self.mmproj = _asset("GEMMA2_GGUF_MMPROJ", root / "mmproj-Q8_0.gguf")
        self.binary = _asset(
            "GEMMA2_LLAMA_SERVER",
            config.DATA_DIR / "runtimes" / "llama-b11827" / "llama-server",
        )
        for asset in (self.model, self.mmproj, self.binary):
            if not asset.is_file():
                raise ModelNotInstalled(
                    f"Local EmbeddingGemma 2 artifact missing: {asset}. "
                    "Install GGUF weights and a compatible llama.cpp explicitly."
                )
        self._process: subprocess.Popen | None = None
        self._token = secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        configured_port = os.environ.get("GEMMA2_SERVER_PORT", "").strip()
        self._port = int(configured_port) if configured_port else _free_loopback_port()
        if not 1024 <= self._port <= 65535:
            raise ValueError("GEMMA2_SERVER_PORT must be 1024–65535")
        atexit.register(self.close)

    def close(self) -> None:
        with self._lock:
            process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

    def _request(self, endpoint: str, payload: dict | None = None, timeout=30) -> dict:
        url = f"http://127.0.0.1:{self._port}{endpoint}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            url, data=data,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def _ready(self) -> bool:
        try:
            return self._request("/health", timeout=2).get("status") == "ok"
        except (OSError, ValueError, urllib.error.HTTPError):
            return False

    def _start(self) -> None:
        if self._ready():
            return
        with self._lock:
            if self._ready():
                return
            if self._process is not None and self._process.poll() is None:
                raise EmbedError("EmbeddingGemma 2 server is running but not healthy")
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = (
                str(self.binary.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            )
            env["HF_HUB_OFFLINE"] = "1"
            self._process = subprocess.Popen(
                [
                    str(self.binary),
                    "-m", str(self.model),
                    "--mmproj", str(self.mmproj),
                    "--embeddings", "--api-key", self._token,
                    "--host", "127.0.0.1", "--port", str(self._port),
                    "-ngl", "0", "-t", "6", "-c", "2048",
                    "-b", "512", "-ub", "512",
                ],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        for _ in range(120):
            if self._ready():
                return
            if self._process is not None and self._process.poll() is not None:
                raise EmbedError(
                    f"EmbeddingGemma 2 local server exited: {self._process.returncode}"
                )
            time.sleep(0.25)
        raise EmbedError("EmbeddingGemma 2 local server did not become ready")

    def _encode(self, content: list) -> np.ndarray:
        self._start()
        vectors: list[list[float]] = []
        for start in range(0, len(content), 4):
            batch = content[start:start + 4]
            try:
                payload = self._request(
                    "/v1/embeddings", {"model": "embeddinggemma-2", "input": batch},
                    timeout=120,
                )
            except (OSError, ValueError) as exc:
                raise EmbedError(f"Local EmbeddingGemma 2 request failed: {exc}") from exc
            results = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
            if len(results) != len(batch):
                raise EmbedError("Local EmbeddingGemma 2 returned incomplete batch")
            vectors.extend(result["embedding"] for result in results)
        return _normalize(vectors)

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        return self._encode([_image_content(image) for image in images])

    def encode_text(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"task: search result | query: {text}" for text in texts])

    def encode_document_text(self, texts: list[str]) -> np.ndarray:
        """Embed OCR captions in bounded chunks to avoid llama.cpp context 500s."""
        chunks: list[str] = []
        spans: list[tuple[int, int]] = []
        for text in texts:
            parts = textwrap.wrap(
                text, width=480, break_long_words=True, break_on_hyphens=False,
            ) or [""]
            start = len(chunks)
            chunks.extend(f"title: none | text: {part}" for part in parts)
            spans.append((start, len(chunks)))
        vectors = self._encode(chunks)
        return _normalize([vectors[start:end].mean(axis=0) for start, end in spans])
