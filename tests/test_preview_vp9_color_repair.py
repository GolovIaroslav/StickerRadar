from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

from PIL import Image


def test_invalid_vp9_color_space_repairs_temporary_bitstream(monkeypatch, tmp_path):
    from app import config, preview

    source = tmp_path / "original.webm"
    source.write_bytes(b"original-video-unchanged")
    output = tmp_path / "frames"
    output.mkdir()
    monkeypatch.setattr(preview, "_preview_dir", lambda _mid: output)
    monkeypatch.setattr(preview, "_probe_duration", lambda _source: 4.0)
    monkeypatch.setattr(config, "FRAME_COUNT", 3)
    calls = []
    repaired = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        if "-bsf:v" in argv:
            assert argv[argv.index("-c:v") + 1] == "copy"
            assert argv[argv.index("-bsf:v") + 1] == "vp9_metadata=color_space=bt709"
            target = Path(argv[-1])
            target.write_bytes(b"temporary-repaired-webm")
            repaired.append(target)
            return SimpleNamespace(returncode=0)
        input_path = Path(argv[argv.index("-i") + 1])
        if input_path == source:
            raise subprocess.CalledProcessError(
                234, argv, stderr=b"[vf] Invalid color space"
            )
        Image.new("RGB", (16, 16), "blue").save(argv[-1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(preview.subprocess, "run", fake_run)
    frames = preview._extract_video({"id": 42, "local_path": str(source)}, "ffmpeg")

    assert [round(pos, 3) for pos, _ in frames] == [0.167, 0.5, 0.833]
    assert all(path.is_file() for _, path in frames)
    assert len([call for call in calls if "-bsf:v" in call]) == 1
    assert repaired and not repaired[0].exists()
    assert source.read_bytes() == b"original-video-unchanged"


def test_unrelated_decode_error_does_not_change_video_metadata(monkeypatch, tmp_path):
    from app import config, preview

    source = tmp_path / "other.webm"
    source.write_bytes(b"video")
    monkeypatch.setattr(preview, "_preview_dir", lambda _mid: tmp_path)
    monkeypatch.setattr(preview, "_probe_duration", lambda _source: 4.0)
    monkeypatch.setattr(config, "FRAME_COUNT", 1)
    calls = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        raise subprocess.CalledProcessError(
            1, argv, stderr=b"[vf] Invalid video header"
        )

    monkeypatch.setattr(preview.subprocess, "run", fake_run)
    assert preview._extract_video({"id": 8, "local_path": str(source)}, "ffmpeg") == []
    assert not any("-bsf:v" in argv for argv in calls)


def test_valid_webm_is_not_remuxed(monkeypatch, tmp_path):
    from app import config, preview

    src = tmp_path / "valid.webm"
    src.write_bytes(b"video")
    monkeypatch.setattr(preview, "_preview_dir", lambda _mid: tmp_path)
    monkeypatch.setattr(preview, "_probe_duration", lambda _source: 4.0)
    monkeypatch.setattr(config, "FRAME_COUNT", 1)
    calls = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        Image.new("RGB", (8, 8), "green").save(argv[-1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(preview.subprocess, "run", fake_run)
    assert len(preview._extract_video({"id": 9, "local_path": str(src)}, "ffmpeg")) == 1
    assert len(calls) == 1
    assert not any("-bsf:v" in argv for argv in calls)
