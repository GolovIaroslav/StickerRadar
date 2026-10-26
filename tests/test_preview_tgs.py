from __future__ import annotations

from types import SimpleNamespace

from PIL import Image


def test_tgs_preview_uses_safe_python_lottie_renderer(monkeypatch, tmp_path):
    from app import config, preview

    source = tmp_path / "sticker.tgs"
    source.write_bytes(b"tgs")
    monkeypatch.setattr(config, "PREVIEWS_DIR", tmp_path / "previews")
    rendered_frames: list[float] = []

    def parse_tgs(path: str):
        assert path == str(source)
        return SimpleNamespace(in_point=0.0, out_point=10.0)

    def export_png(_animation, destination: str, *, frame: float):
        rendered_frames.append(frame)
        Image.new("RGBA", (2, 2), "white").save(destination)

    monkeypatch.setattr(preview, "_load_tgs_renderer", lambda: (parse_tgs, export_png))

    frames = preview._extract_tgs({"id": 42, "local_path": str(source)})

    assert [position for position, _path in frames] == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert rendered_frames == [1.0, 3.0, 5.0, 7.0, 9.0]
    assert all(path.is_file() for _position, path in frames)
