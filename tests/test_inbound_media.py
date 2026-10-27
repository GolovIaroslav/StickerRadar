from __future__ import annotations

from pathlib import Path

from PIL import Image


def test_extract_inbound_static_image(tmp_path: Path):
    from app.inbound_media import extract_inbound_frames

    source = tmp_path / "incoming.webp"
    Image.new("RGBA", (16, 12), (255, 0, 0, 128)).save(source)
    frames = extract_inbound_frames(source, tmp_path / "frames")

    assert len(frames) == 1
    with Image.open(frames[0]) as image:
        assert image.mode == "RGB"
        assert image.size == (16, 12)


def test_extract_inbound_gif_samples_multiple_frames(tmp_path: Path, monkeypatch):
    from app import inbound_media

    monkeypatch.setattr(inbound_media.config, "FRAME_COUNT", 3)
    source = tmp_path / "incoming.gif"
    images = [Image.new("RGB", (12, 12), (i * 30, 0, 0)) for i in range(5)]
    images[0].save(source, save_all=True, append_images=images[1:], duration=50, loop=0)

    frames = inbound_media.extract_inbound_frames(source, tmp_path / "frames")
    assert len(frames) == 3
    assert all(path.exists() for path in frames)



def test_inbound_public_vp9_edge_cases(tmp_path: Path, monkeypatch):
    """Previously undecodable public WebMs must be searchable as incoming media."""
    import hashlib

    import pytest

    from app import inbound_media

    assets = (Path("/home/jar/Documents/projects/StickerRadar") /
              "data/diagnostics/20261027-public-gallery-stress-v1/assets")
    samples = ("5825925405319631300.webm", "5334698266120436813.webm")
    if not all((assets / item).is_file() for item in samples):
        pytest.skip("Frozen public video assets are not installed")
    monkeypatch.setattr(inbound_media.config, "FRAME_COUNT", 3)
    for filename in samples:
        source = assets / filename
        sha_before = hashlib.sha256(source.read_bytes()).hexdigest()
        frames = inbound_media.extract_inbound_frames(
            source, tmp_path / filename.removesuffix(".webm")
        )
        assert 1 <= len(frames) <= 3
        with Image.open(frames[0]) as image:
            image.verify()
        assert hashlib.sha256(source.read_bytes()).hexdigest() == sha_before


def test_inbound_corrupt_non_vp9_fails_without_rewrite(tmp_path: Path):
    import pytest

    from app.inbound_media import extract_inbound_frames

    source = tmp_path / "broken.mp4"
    source.write_bytes(b"deliberately invalid public-only synthetic test media")
    with pytest.raises(RuntimeError, match="could not extract frames"):
        extract_inbound_frames(source, tmp_path / "out")
    assert source.read_bytes() == b"deliberately invalid public-only synthetic test media"
