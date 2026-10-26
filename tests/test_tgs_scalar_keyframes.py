from __future__ import annotations

from types import SimpleNamespace

from PIL import Image


def test_scalar_keyframe_normalizer_is_limited_to_timed_numeric_starts():
    from app.preview import _normalize_scalar_keyframes

    data = {
        "layers": [
            {"ks": {"o": {"k": [{"t": 0, "s": 100}, {"t": 10, "s": 0}]}}, "s": 4},
            {"ks": {"p": {"k": [{"t": 0, "s": [100, 200]}]}}, "s": True},
            {"t": 3, "s": "unchanged"},
        ],
    }
    assert _normalize_scalar_keyframes(data) == 2
    assert data["layers"][0]["ks"]["o"]["k"] == [
        {"t": 0, "s": [100]}, {"t": 10, "s": [0]},
    ]
    assert data["layers"][0]["s"] == 4
    assert data["layers"][1]["s"] is True
    assert data["layers"][1]["ks"]["p"]["k"][0]["s"] == [100, 200]


def test_tgs_recovers_only_known_vector_scalar_type_error(monkeypatch, tmp_path):
    from app import preview

    source = tmp_path / "animated.tgs"
    source.write_bytes(b"fixture")
    repaired = SimpleNamespace(in_point=0.0, out_point=20.0, layers=[])
    observed = []

    def parse(_src):
        raise TypeError("NVector() argument after * must be an iterable, not int")

    def export(_animation, path, *, frame):
        observed.append(frame)
        Image.new("RGB", (12, 12), "orange").save(path)

    monkeypatch.setattr(preview, "_load_tgs_renderer", lambda: (parse, export))
    monkeypatch.setattr(preview, "_load_scalar_tgs_animation", lambda _src: repaired)
    monkeypatch.setattr(preview, "_preview_dir", lambda _id: tmp_path)
    monkeypatch.setattr(preview, "_frame_positions", lambda _n: [0.25, 0.75])

    result = preview._extract_tgs_lottie({"id": 123, "local_path": str(source)})
    assert [round(pos, 2) for pos, _ in result] == [0.25, 0.75]
    assert observed == [5.0, 15.0]
    assert all(path.is_file() for _, path in result)


def test_tgs_unrelated_parser_errors_are_not_masked(monkeypatch, tmp_path):
    from app import preview

    source = tmp_path / "other.tgs"
    source.write_bytes(b"fixture")

    def parse(_src):
        raise TypeError("unrelated parser error")

    monkeypatch.setattr(preview, "_load_tgs_renderer", lambda: (parse, None))
    monkeypatch.setattr(
        preview, "_load_scalar_tgs_animation",
        lambda _src: (_ for _ in ()).throw(AssertionError("must not normalize")),
    )
    monkeypatch.setattr(preview, "_preview_dir", lambda _id: tmp_path)
    assert preview._extract_tgs_lottie({"id": 456, "local_path": str(source)}) == []
