from __future__ import annotations

from types import SimpleNamespace

from PIL import Image


def test_tgs_ignores_unrenderable_generic_layers(monkeypatch, tmp_path):
    from app import preview

    source = tmp_path / "sample.tgs"
    source.write_bytes(b"fixture")
    valid = SimpleNamespace(matte_mode=None)
    unsupported = SimpleNamespace(index=9)
    animation = SimpleNamespace(
        in_point=0.0, out_point=60.0, layers=[valid, unsupported],
    )

    def fake_export(doc, destination, frame):
        assert doc.layers == [valid]
        Image.new("RGB", (16, 16), "red").save(destination)

    monkeypatch.setattr(
        preview, "_load_tgs_renderer",
        lambda: (lambda _path: animation, fake_export),
    )
    monkeypatch.setattr(preview, "_preview_dir", lambda _id: tmp_path)
    monkeypatch.setattr(preview, "_frame_positions", lambda _count: [0.5])
    result = preview._extract_tgs_lottie({"id": 7, "local_path": str(source)})
    assert len(result) == 1
    assert result[0][1].is_file()


def test_tgs_renderer_accepts_minimal_animation_without_layers(monkeypatch, tmp_path):
    from app import preview

    source = tmp_path / "minimal.tgs"
    source.write_bytes(b"fixture")
    animation = SimpleNamespace(in_point=0.0, out_point=10.0)

    def fake_export(_doc, destination, frame):
        Image.new("RGB", (8, 8), "blue").save(destination)

    monkeypatch.setattr(
        preview, "_load_tgs_renderer",
        lambda: (lambda _path: animation, fake_export),
    )
    monkeypatch.setattr(preview, "_preview_dir", lambda _id: tmp_path)
    monkeypatch.setattr(preview, "_frame_positions", lambda _count: [0.5])
    assert len(preview._extract_tgs_lottie({"id": 8, "local_path": str(source)})) == 1
