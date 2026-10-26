"""Explicit model installation commands.

Nothing in this module is imported by runtime model loaders. Installation is an
intentional, user-visible side effect reached only through the explicit CLI.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from app.model_artifacts import (
    ARTIFACTS,
    artifact_ready,
    default_model_path,
    get_artifact,
    readiness_message,
)


def _shell_command(parts: list[str]) -> str:
    return shlex.join(parts)


def _configured_path(item) -> Path | None:
    from app import config
    if item.key == "embedding:embeddinggemma2-gguf":
        return Path(config.MODEL_ROOT) / "embeddinggemma-2"
    if item.key == "vlm:internvl2.5-1b-q8" and config.VLM_MODEL_PATH:
        return Path(config.VLM_MODEL_PATH).expanduser()
    if item.key == "vlm:qwen2-vl-2b-q4" and config.VLM_MODEL_PATH:
        configured = Path(config.VLM_MODEL_PATH).expanduser()
        if "qwen" in str(configured).lower():
            return configured
    if item.key == "text-embed:qwen3-0.6b" and config.TEXT_EMBED_MODEL_PATH:
        return Path(config.TEXT_EMBED_MODEL_PATH).expanduser()
    if item.key == "ocr:ppocrv5-eslav":
        det_dir = Path(config.OCR_SHADOW_DET_DIR).expanduser() if config.OCR_SHADOW_DET_DIR else None
        rec_dir = Path(config.OCR_SHADOW_REC_DIR).expanduser() if config.OCR_SHADOW_REC_DIR else None
        if det_dir and rec_dir and det_dir.parent == rec_dir.parent:
            return det_dir.parent
    return Path(config.MODEL_ROOT).expanduser() / item.key.replace(":", "-")


def installation_id_for_model(model_name: str) -> str:
    """Return the CLI id that installs a configured embedding model."""
    if model_name == "google/embeddinggemma-2-gguf":
        return "embedding:embeddinggemma2-gguf"
    for item in ARTIFACTS:
        if item.capability == "embedding" and item.source == model_name:
            return item.key
    return model_name


def install_command(model_id: str, destination: str | Path | None = None) -> str:
    """Build the copy/paste command shown by the Telegram bot."""
    command = ["uv", "run", "python", "-m", "app", "model", "install", "--id", model_id, "--yes"]
    if destination:
        command.extend(["--path", str(destination)])
    return _shell_command(command)


def installation_hint(model_id: str) -> str:
    """Return a truthful setup hint for artifacts without a download recipe."""
    if model_id == "ocr:rapidocr":
        return "uv add rapidocr-onnxruntime"
    if model_id == "ocr:easyocr":
        return "uv add easyocr"
    if model_id == "ocr:glm-ocr":
        return "Install llama.cpp and put llama-cli in PATH"
    return install_command(model_id)


def status_lines() -> list[str]:
    lines = []
    for item in ARTIFACTS:
        ready = artifact_ready(item, _configured_path(item))
        lines.append(f"{'READY' if ready else 'NOT INSTALLED':13} {item.key:32} {item.size:24} {item.source}")
    return lines


def _print_text_embed_env_lines(target: Path, item) -> None:
    if item.key != "text-embed:qwen3-0.6b":
        return
    model_file = target if target.is_file() else target / item.files[0]
    llama_server = shutil.which("llama-server") or ""
    print("Set these two path values in .env:")
    print(f"TEXT_EMBED_MODEL_PATH={model_file}")
    print(f"TEXT_EMBED_LLAMA_SERVER_PATH={llama_server}")


def _print_ppocr_env_lines(target: Path, item) -> None:
    if item.key != "ocr:ppocrv5-eslav":
        return
    print("Set these values in .env after creating the separate PaddleOCR venv:")
    print("OCR_SHADOW_PYTHON=<path-to-ppocr-venv-python-executable>")
    print(f"OCR_SHADOW_DET_DIR={target / 'det'}")
    print(f"OCR_SHADOW_REC_DIR={target / 'rec'}")


def install_artifact(key: str, destination: str | Path | None = None, *, yes: bool = False) -> int:
    item = get_artifact(key)
    if item is None:
        from app.models import get as get_model

        model = get_model(key)
        if model is None or "/" not in model.key:
            raise ValueError(f"Unknown artifact or embedding model: {key}")
        return _install_huggingface_model(model.key, destination, yes=yes)
    target = (Path(destination).expanduser() if destination else _configured_path(item)).resolve()
    if artifact_ready(item, target):
        print(f"Already installed: {target}")
        _print_text_embed_env_lines(target, item)
        _print_ppocr_env_lines(target, item)
        return 0
    print(f"About to install: {item.label}")
    print(f"  Source: {item.source}\n  Size: {item.size}\n  Destination: {target}")
    if not yes:
        print("Nothing downloaded. Re-run with --yes to confirm this explicit installation.")
        return 2
    if item.components:
        target.mkdir(parents=True, exist_ok=True)
        for source, directory in item.components:
            base = ["download", source, "--local-dir", str(target / directory)]
            command = (["hf"] + base) if shutil.which("hf") else [
                sys.executable, "-c",
                "from huggingface_hub.cli.hf import main; main()",
                "hf", *base,
            ]
            print("Running explicit installer command:", _shell_command(command))
            subprocess.run(command, check=True)
        _print_ppocr_env_lines(target, item)
        return 0
    if item.source.startswith("ggml-org/") or "GGUF" in item.source or item.capability == "embedding":
        target.mkdir(parents=True, exist_ok=True)
        repo = item.source.split(":", 1)[0]
        base = ["download", repo]
        if item.files:
            base.extend(item.files)
        if item.revision:
            base.extend(["--revision", item.revision])
        base.extend(["--local-dir", str(target)])
        command = (["hf"] + base) if shutil.which("hf") else [
            sys.executable, "-c",
            "from huggingface_hub.cli.hf import main; main()",
            "hf", *base,
        ]
        print("Running explicit installer command:", _shell_command(command))
        subprocess.run(command, check=True)
        _print_text_embed_env_lines(target, item)
        return 0
    raise RuntimeError(
        f"No safe installer recipe exists for {item.source!r}. "
        "Use a local path and configure it explicitly instead of guessing files."
    )


def _install_huggingface_model(
    model_name: str, destination: str | Path | None = None, *, yes: bool = False
) -> int:
    """Install a registry model into the canonical local directory."""
    from app.models import get as get_model
    model = get_model(model_name)
    if model is None:
        raise ValueError(f"Unknown embedding model: {model_name}")

    target = (Path(destination).expanduser() if destination else default_model_path(model_name)).resolve()
    if target.exists() and any(target.iterdir()):
        print(f"Already installed: {target}")
        print(f"MODEL_NAME={model_name}")
        print(f"EMBEDDING_MODEL_PATH={target}")
        return 0
    print(f"About to install: {model.key}")
    print(f"  Size: {model.size}\n  Destination: {target}")
    if not yes:
        print("Nothing downloaded. Re-run with --yes to confirm this explicit installation.")
        return 2

    target.mkdir(parents=True, exist_ok=True)
    base = ["download", model.key, "--local-dir", str(target)]
    command = (["hf"] + base) if shutil.which("hf") else [
        sys.executable,
        "-c",
        "from huggingface_hub.cli.hf import main; main()",
        "hf",
        *base,
    ]
    print("Running explicit installer command:", _shell_command(command))
    subprocess.run(command, check=True)
    print(f"Installed model at: {target}")
    print(f"MODEL_NAME={model_name}")
    print(f"EMBEDDING_MODEL_PATH={target}")
    return 0


def describe(key: str) -> None:
    item = get_artifact(key)
    if item is None:
        raise ValueError(f"Unknown artifact: {key}")
    print(item.label)
    print(f"  id: {item.key}\n  source: {item.source}\n  size: {item.size}")
    print(f"  license: {item.license}\n  notes: {item.notes}")
    print(readiness_message(item))
