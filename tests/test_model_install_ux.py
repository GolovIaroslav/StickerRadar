from __future__ import annotations

from types import SimpleNamespace


def test_embedding_registry_default_prefers_siglip2_base():
    from app.models import default

    assert default().key == "google/siglip2-base-patch16-224"


def test_open_clip_registry_entry_exposes_pretrained_tag():
    from app.models import get

    entry = get("apple/MobileCLIP2-S2")
    assert entry is not None
    assert entry.loader == "open_clip"
    assert entry.open_clip_pretrained == "dfndr2b"


def test_verified_and_experimental_flags_match_measured_embedding_status():
    from app.models import get

    nano = get("jinaai/jina-embeddings-v5-omni-nano-retrieval")
    small = get("jinaai/jina-embeddings-v5-omni-small-retrieval")
    mexma = get("visheratin/mexma-siglip2")

    assert nano is not None and nano.verified and nano.experimental
    assert small is not None and small.verified and small.experimental
    assert mexma is not None and mexma.experimental and not mexma.verified


def test_embedding_install_command_defaults_to_none_needed():
    from app.models import get_install_command

    assert get_install_command("google/siglip2-base-patch16-224") == "No extra install needed"


def test_embedding_install_command_surfaces_extra_dependencies():
    from app.models import get_install_command

    assert get_install_command("jinaai/jina-clip-v2") == "uv add einops timm requests"


def test_ocr_install_plan_includes_selected_embedding_and_ocr_choices():
    from app.models import get_install_command
    from app.setup_wizard import OCR_PROFILES, install_plan_lines

    embedding_cmd = get_install_command("jinaai/jina-clip-v2")
    ocr = next(p for p in OCR_PROFILES if p.key == "easyocr")

    lines = install_plan_lines(embedding_install=embedding_cmd, ocr_install=ocr.install_hint)

    assert any("Embedding model:" in line for line in lines)
    assert any("uv add einops" in line for line in lines)
    assert any("OCR:" in line for line in lines)
    assert any("uv add easyocr" in line for line in lines)


def test_ocr_install_plan_skips_noop_lines():
    from app.setup_wizard import install_plan_lines

    lines = install_plan_lines(embedding_install="No extra install needed", ocr_install="No extra install")

    assert lines == ["No extra installs are required for the selected embedding + OCR setup."]


def test_telegram_install_command_is_copy_pasteable():
    from app.model_installer import install_command, installation_id_for_model

    install_id = installation_id_for_model("google/siglip2-base-patch16-224")

    assert install_id == "embedding:siglip2-base"
    assert install_command(install_id) == (
        "uv run python -m app model install --id embedding:siglip2-base --yes"
    )


def test_registry_model_install_command_uses_the_model_name():
    from app.model_installer import install_command, installation_id_for_model

    install_id = installation_id_for_model("google/siglip2-large-patch16-256")

    assert install_id == "google/siglip2-large-patch16-256"
    assert "--id google/siglip2-large-patch16-256 --yes" in install_command(install_id)


def test_installer_directory_is_resolved_by_runtime(monkeypatch, tmp_path):
    from app import config
    from app.model_artifacts import resolve_model_path

    model_dir = tmp_path / "embedding-siglip2-base"
    model_dir.mkdir()
    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path)

    assert resolve_model_path("google/siglip2-base-patch16-224") == model_dir.resolve()


async def test_bot_models_shows_the_active_model_install_command(monkeypatch, tmp_path):
    from app import bot, config

    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(config, "MODEL_NAME", "google/siglip2-base-patch16-224")
    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(config, "EMBEDDING_MODEL_PATH", "")
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=10),
        answers=[],
    )

    async def answer(text, **_kwargs):
        message.answers.append(text)

    message.answer = answer
    await bot.cmd_models(message)

    assert len(message.answers) == 1
    assert "❌ missing" in message.answers[0]
    assert "uv run python -m app model install --id embedding:siglip2-base --yes" in message.answers[0]
    assert "uv run python -m app sync --reindex" in message.answers[0]


async def test_bot_models_recognizes_locally_installed_gemma_gguf(monkeypatch, tmp_path):
    from app import bot, config

    directory = tmp_path / "embeddinggemma-2"
    directory.mkdir()
    for name in ("embeddinggemma-2-UD-Q6_K_XL.gguf", "mmproj-Q8_0.gguf"):
        (directory / name).write_bytes(b"GGUF")
    monkeypatch.setattr(config, "OWNER_USER_ID", 10)
    monkeypatch.setattr(config, "MODEL_NAME", "google/embeddinggemma-2-gguf")
    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(config, "EMBEDDING_MODEL_PATH", "")
    message = SimpleNamespace(from_user=SimpleNamespace(id=10), answers=[])

    async def answer(text, **_kwargs):
        message.answers.append(text)

    message.answer = answer
    await bot.cmd_models(message)
    assert message.answers and "✅ installed" in message.answers[0]
