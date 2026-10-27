"""Frames match a frozen public download; no partial outputs on failures."""
import hashlib
import json

import pytest

from scripts.prepare_public_stickerqueries_frames import prepare


def fixture(tmp_path):
    data = {
        "study": "public-stickerqueries-human-english-target-retrieval-v1",
        "source_revision": "c28a358226990ef183703bb3797c2b4c5b59e73c",
        "selected_queries": 96,
        "items": [
            {"sticker_id": f"{101000000000+i}.{ext}", "format": ext, "queries": ["hi", "hello"]}
            for i, ext in enumerate(["png"] * 16 + ["gif"] * 16 + ["webm"] * 16)
        ],
    }
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps(data))
    assets = tmp_path / "assets"
    assets.mkdir()
    files = []
    for x in data["items"]:
        file = assets / x["sticker_id"]
        file.write_bytes(x["sticker_id"].encode())
        files.append({
            "sticker_id": x["sticker_id"],
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        })
    (assets / "files_manifest.json").write_text(json.dumps({
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
        "upstream_revision": data["source_revision"],
        "files": files,
    }))
    return sample, assets, tmp_path / "frames"


def fake_extract(source, destination):
    destination.mkdir()
    path = destination / "frame_000.png"
    path.write_bytes(source.name.encode())
    return [path]


def test_frozen_frames_from_downloaded_public_media(tmp_path):
    sample, assets, output = fixture(tmp_path)
    result = prepare(sample, assets, output, fake_extract)
    assert len(result["frames"]) == 48
    assert result["frame_count"] == 48
    assert (output / "frames_manifest.json").is_file()
    assert (output.stat().st_mode & 0o777) == 0o700
    with pytest.raises(ValueError, match="fresh"):
        prepare(sample, assets, output, fake_extract)


def test_tampered_download_fails_without_creating_frames(tmp_path):
    sample, assets, output = fixture(tmp_path)
    (assets / "101000000000.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Public binary changed"):
        prepare(sample, assets, output, fake_extract)
    assert not output.exists()
    assert not list(tmp_path.glob(".public-frames-*"))


def test_frame_extractor_must_not_leak_paths(tmp_path):
    sample, assets, output = fixture(tmp_path)
    with pytest.raises(ValueError, match="outside study"):
        prepare(sample, assets, output, lambda _a, _b: [tmp_path / "wrong.png"])
    assert not output.exists()



def test_real_public_reserved_vp9_repair_without_touching_source(tmp_path, monkeypatch):
    """Integration: pinned public 33ms VP9 has invalid reserved color metadata."""
    import hashlib
    from pathlib import Path

    from app import config
    from app.inbound_media import extract_inbound_frames
    from scripts.prepare_public_stickerqueries_frames import public_webm_frames

    sample = (Path("/home/jar/Documents/projects/StickerRadar") /
              "data/diagnostics/20261027-public-gallery-stress-v1/assets/"
              "5825925405319631300.webm")
    if not sample.is_file():
        pytest.skip("Public benchmark media not available in this environment")
    monkeypatch.setattr(config, "FRAME_COUNT", 3)
    original = hashlib.sha256(sample.read_bytes()).hexdigest()
    frame_dir = tmp_path / "frames"
    # Exercise the experiment-only fallback even though inbound_media now
    # handles this file itself; a legacy extractor would still fail.
    def legacy_extract(path, destination):
        if path == sample:
            raise RuntimeError("legacy decoder cannot read reserved VP9 colorspace")
        return extract_inbound_frames(path, destination)

    paths, repaired = public_webm_frames(sample, frame_dir, legacy_extract)
    assert repaired == "vp9_color_metadata" and 1 <= len(paths) <= 3
    assert all(f.is_file() and f.stat().st_size > 0 for f in paths)
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == original
    assert not list(tmp_path.glob("*.fixed.webm"))



def test_short_one_frame_public_webm_uses_first_frame(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from app import config
    from scripts.prepare_public_stickerqueries_frames import public_webm_frames

    source = (Path("/home/jar/Documents/projects/StickerRadar") /
              "data/diagnostics/20261027-public-gallery-stress-v1/assets/"
              "5334698266120436813.webm")
    if not source.is_file():
        pytest.skip("Pinned public WebM not available")
    monkeypatch.setattr(config, "FRAME_COUNT", 3)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    # Simulate the historical seek-only decoder to exercise the study's
    # independent first-frame retry, regardless of current inbound fixes.
    def legacy_extract(_path, destination):
        destination.mkdir(parents=True, exist_ok=True)
        raise RuntimeError("legacy decoder missed the only frame")

    paths, fallback = public_webm_frames(source, tmp_path / "frames", legacy_extract)
    assert fallback == "first_frame"
    assert len(paths) == 1 and paths[0].stat().st_size > 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
