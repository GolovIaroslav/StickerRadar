from __future__ import annotations

from pathlib import Path

import pytest


def test_missing_glm_selects_locally_available_ppocr(monkeypatch):
    from app import config, ocr

    monkeypatch.setattr(config, "OCR_BACKEND", "glm-ocr")
    monkeypatch.setattr(config, "OCR_FALLBACK_ENABLED", False)
    monkeypatch.setattr(
        ocr, "is_backend_available",
        lambda backend: backend == "ppocrv5-eslav",
    )

    assert ocr.effective_backend_name() == "ppocrv5-eslav"
    assert ocr.current_provenance("ppocrv5-eslav") == (
        "ppocrv5-eslav", "PaddlePaddle/eslav_PP-OCRv5_mobile_rec", "ppocrv5-v1",
    )


def test_ppocr_frame_dispatch_normalizes_text(monkeypatch):
    from app import ocr, shadow_ocr

    source = Path("frame.png")
    monkeypatch.setattr(
        shadow_ocr, "run_ppocr_worker",
        lambda paths: [
            shadow_ocr.ShadowOCRResult(source, "Пятница!", [], [0.8, 0.9])
        ],
    )

    result = ocr._ocr_backend("ppocrv5-eslav", [source])
    assert result[0][:2] == ("Пятница!", "пятница")
    assert result[0][2] == pytest.approx(0.85)
