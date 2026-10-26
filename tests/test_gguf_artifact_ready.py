from __future__ import annotations


def test_embeddinggemma_local_files_report_ready_without_hf_cache(monkeypatch, tmp_path):
    from app import config, model_artifacts

    root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_ROOT", root)
    artifact = model_artifacts.get_artifact("embedding:embeddinggemma2-gguf")
    assert artifact is not None
    assert not model_artifacts.artifact_ready(artifact)

    target = root / "embeddinggemma-2"
    target.mkdir(parents=True)
    for name in artifact.files:
        (target / name).write_bytes(b"GGUF")
    assert model_artifacts.artifact_ready(artifact)


def test_embeddinggemma_install_status_resolves_local_artifact(monkeypatch, tmp_path):
    from app import config, model_installer

    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path / "models")
    target = config.MODEL_ROOT / "embeddinggemma-2"
    target.mkdir(parents=True)
    (target / "embeddinggemma-2-UD-Q6_K_XL.gguf").write_bytes(b"GGUF")
    (target / "mmproj-Q8_0.gguf").write_bytes(b"GGUF")
    assert model_installer.installation_id_for_model("google/embeddinggemma-2-gguf") == (
        "embedding:embeddinggemma2-gguf"
    )
    assert model_installer._configured_path(
        model_installer.get_artifact("embedding:embeddinggemma2-gguf")
    ) == target
    assert any(
        line.startswith("READY") and "embedding:embeddinggemma2-gguf" in line
        for line in model_installer.status_lines()
    )
