from __future__ import annotations


def test_summarize_benchmark_counts_exact_and_nonempty_matches():
    from app.ocr_benchmark import BenchmarkRow, summarize_benchmark

    rows = [
        BenchmarkRow(path="one.webp", expected_text="Привет", expected_norm="привет"),
        BenchmarkRow(path="two.webp", expected_text="мир", expected_norm="мир"),
        BenchmarkRow(path="three.webp", expected_text="", expected_norm=""),
    ]
    outputs = [
        ("Привет!", "привет", 0.91),
        ("", "", 0.0),
        ("лишний текст", "лишний текст", 0.55),
    ]

    summary = summarize_benchmark(
        backend="easyocr",
        use_gpu=True,
        rows=rows,
        outputs=outputs,
        seconds=3.25,
        ram_peak_mb=512.0,
        vram_peak_delta_mb=256.0,
    )

    assert summary["backend"] == "easyocr"
    assert summary["use_gpu"] is True
    assert summary["count"] == 3
    assert summary["nonempty_outputs"] == 2
    assert summary["exact_norm_matches"] == 1
    assert summary["empty_expected_rows"] == 1
    assert summary["seconds"] == 3.25
    assert summary["per_image_ms"] == round(3.25 / 3 * 1000, 1)
    assert summary["samples"][0]["got"] == "Привет!"


def test_build_benchmark_env_disables_fallback_and_sets_backend_flags():
    from app.ocr_benchmark import build_benchmark_env

    env = build_benchmark_env(
        backend="glm-ocr",
        use_gpu=True,
        llm_repo="ggml-org/GLM-OCR-GGUF:Q8_0",
    )

    assert env["OCR_BACKEND"] == "glm-ocr"
    assert env["OCR_USE_GPU"] == "true"
    assert env["OCR_FALLBACK_ENABLED"] == "false"
    assert env["OCR_LLM_REPO"] == "ggml-org/GLM-OCR-GGUF:Q8_0"


def _fake_ocr_catalog(tmp_path, monkeypatch):
    import sqlite3

    from app import config

    db_path = tmp_path / "test.sqlite"
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE media_items (id INTEGER PRIMARY KEY, media_kind TEXT, "
        "sticker_format TEXT, local_path TEXT, ocr_text TEXT)"
    )
    paths = [tmp_path / f"{i}.webp" for i in range(1, 4)]
    for image in paths:
        image.write_bytes(b"not used for inference")
    con.executemany(
        "INSERT INTO media_items VALUES (?, ?, ?, ?, ?)",
        [(i, "sticker", "static", str(path), "old inaccurate OCR")
         for i, path in enumerate(paths, start=1)],
    )
    con.commit()
    con.close()
    monkeypatch.setattr(config, "DB_PATH", db_path)
    return paths


def test_benchmark_requires_explicit_reference_source(tmp_path, monkeypatch):
    import pytest

    from app.ocr_benchmark import sample_rows

    _fake_ocr_catalog(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="--labels|agreement"):
        sample_rows(limit=20, seed=42)


def test_annotated_benchmark_uses_visible_labels_not_indexed_ocr(tmp_path, monkeypatch):
    import json

    from app.ocr_benchmark import sample_rows

    paths = _fake_ocr_catalog(tmp_path, monkeypatch)
    corpus = tmp_path / "visual.json"
    corpus.write_text(json.dumps({
        "reference_origin": "assistant-visual",
        "items": [
            {"id": 1, "label": "actually visible", "visibility": "clear"},
            {"id": 2, "label": "", "visibility": "no_text"},
            {"id": 3, "label": "uncertain", "visibility": "partial"},
        ],
    }), encoding="utf-8")
    selected = sample_rows(limit=20, seed=42, labels_path=corpus)
    assert {r.path for r in selected} == {str(paths[0]), str(paths[1])}
    assert {r.expected_text for r in selected} == {"actually visible", ""}
    assert all(r.expected_text != "old inaccurate OCR" for r in selected)


def test_benchmark_baseline_ocr_agreement_is_explicit_opt_in(tmp_path, monkeypatch):
    from app.ocr_benchmark import sample_rows

    _fake_ocr_catalog(tmp_path, monkeypatch)
    rows = sample_rows(limit=2, seed=42, agreement_with_indexed_ocr=True)
    assert len(rows) == 2
    assert all(row.expected_text == "old inaccurate OCR" for row in rows)


def test_benchmark_rejects_duplicate_or_contradictory_visual_labels(tmp_path, monkeypatch):
    import json

    import pytest

    from app.ocr_benchmark import sample_rows

    _fake_ocr_catalog(tmp_path, monkeypatch)
    corpus = tmp_path / "visual.json"
    for bad in [
        [{"id": 1, "label": "first", "visibility": "clear"},
         {"id": 1, "label": "second", "visibility": "clear"}],
        [{"id": 1, "label": "", "visibility": "clear"}],
        [{"id": 1, "label": "not empty", "visibility": "no_text"}],
    ]:
        corpus.write_text(json.dumps({
            "reference_origin": "assistant-visual", "items": bad,
        }), encoding="utf-8")
        with pytest.raises(ValueError):
            sample_rows(limit=10, seed=1, labels_path=corpus)


def test_summarize_benchmark_distinguishes_blank_ground_truth_and_ocr_errors():
    from app.ocr_benchmark import BenchmarkRow, summarize_benchmark

    rows = [
        BenchmarkRow(path="a.webp", expected_text="hello", expected_norm="hello"),
        BenchmarkRow(path="b.webp", expected_text="", expected_norm=""),
    ]
    report = summarize_benchmark(
        backend="rapidocr", use_gpu=False, rows=rows,
        outputs=[("hello", "hello", 0.9), ("", "", 0.0)],
        seconds=1.0, ram_peak_mb=None, vram_peak_delta_mb=None,
    )
    assert report["exact_norm_matches"] == 1
    assert report["blank_reference_correct"] == 1
    assert report["false_positive_on_blank"] == 0
    assert report["character_error_rate"] == 0.0


def test_ocr_benchmark_cli_requires_reference_and_forwards_label_file(
    monkeypatch, capsys, tmp_path,
):
    import sys

    import pytest

    import app.__main__ as cli

    monkeypatch.setattr(sys, "argv", ["app", "ocr-benchmark", "--backend", "rapidocr"])
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2
    assert "--labels" in capsys.readouterr().err

    received = []
    monkeypatch.setattr(cli, "cmd_ocr_benchmark", lambda args: received.append(args))
    labels = tmp_path / "private.json"
    labels.write_text("{}")
    monkeypatch.setattr(sys, "argv", [
        "app", "ocr-benchmark", "--backend", "rapidocr", "--labels", str(labels),
    ])
    cli.main()
    assert len(received) == 1 and received[0].labels == labels
    assert received[0].agreement_with_indexed_ocr is False

    missing = tmp_path / "missing.json"
    monkeypatch.setattr(sys, "argv", [
        "app", "ocr-benchmark", "--backend", "rapidocr", "--labels", str(missing),
    ])
    with pytest.raises(SystemExit) as invalid:
        cli.main()
    assert invalid.value.code == 2
    assert "OCR reference labels not found" in capsys.readouterr().err

    received.clear()
    monkeypatch.setattr(sys, "argv", [
        "app", "ocr-benchmark", "--backend", "ppocrv5-eslav",
        "--agreement-with-indexed-ocr",
    ])
    cli.main()
    assert received[0].backend == "ppocrv5-eslav"
    assert received[0].agreement_with_indexed_ocr is True


def test_benchmark_corpus_cer_excludes_blank_references_but_checks_false_positives():
    from app.ocr_benchmark import BenchmarkRow, summarize_benchmark

    rows = [
        BenchmarkRow("a.webp", "hello", "hello"),
        BenchmarkRow("b.webp", "", ""),
        BenchmarkRow("c.webp", "мир", "мир"),
    ]
    output = [("hllo", "hllo", 0.9), ("noise", "noise", 0.4), ("мир", "мир", 0.9)]
    result = summarize_benchmark(
        backend="ppocrv5-eslav", use_gpu=False, rows=rows, outputs=output,
        seconds=1.0, ram_peak_mb=100.0, vram_peak_delta_mb=None,
    )
    assert result["reference_characters"] == 8
    assert result["character_error_rate"] == 0.125
    assert result["false_positive_on_blank"] == 1
    assert result["blank_reference_correct"] == 0


def test_run_benchmark_returns_labeled_report_not_none(monkeypatch, tmp_path):
    from app import ocr_benchmark

    corpus = tmp_path / "labels.json"
    corpus.write_text('{"reference_origin":"assistant-visual","items":[]}')
    monkeypatch.setattr(
        ocr_benchmark, "sample_rows", lambda **_kwargs: [
            ocr_benchmark.BenchmarkRow(str(tmp_path / "one.webp"), "видно", "видно")
        ],
    )
    monkeypatch.setattr(ocr_benchmark, "is_backend_available", lambda _backend: True)
    monkeypatch.setattr(ocr_benchmark, "ocr_frames", lambda _paths: [("видно", "видно", 0.8)])
    monkeypatch.setattr(ocr_benchmark, "_maxrss_mb", lambda: 0.0)

    class NoVram:
        def start(self):
            pass

        def stop(self):
            return None

    monkeypatch.setattr(ocr_benchmark, "VramSampler", NoVram)
    report = ocr_benchmark.run_benchmark(
        backend="rapidocr", limit=1, seed=1, use_gpu=False, llm_repo="unused",
        labels_path=corpus,
    )
    assert report is not None
    assert report["reference_mode"] == "supplied_visual_annotations"
    assert report["reference_origin"] == "assistant-visual"
    assert report["independent_human_review_verified"] is False
    assert report["exact_norm_matches"] == 1


    baseline = ocr_benchmark.run_benchmark(
        backend="rapidocr", limit=1, seed=1, use_gpu=False, llm_repo="unused",
        agreement_with_indexed_ocr=True,
    )
    assert baseline["reference_mode"] == "indexed_ocr_agreement_not_accuracy"
    assert baseline["reference_origin"] == "existing_stored_ocr"
    assert baseline["independent_human_review_verified"] is False
