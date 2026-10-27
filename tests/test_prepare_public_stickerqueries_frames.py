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
