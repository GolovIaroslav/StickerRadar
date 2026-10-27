"""Frozen public VLM images cannot be swapped, relabeled, or escaped."""
import hashlib
import json

import pytest
from PIL import Image

from scripts import generate_public_vlm_captions as cap


def fixture(tmp_path):
    sample = tmp_path / "sample.json"
    rows = [{"sticker_id": f"{123456789000+i}.png", "format": "png",
             "queries": ["cat waving", "hello cat"]} for i in range(48)]
    sample.write_text(json.dumps({
        "study": "public-stickerqueries-human-english-target-retrieval-v1",
        "selected_queries": 96, "items": rows,
    }))
    frames = tmp_path / "frames"
    frames.mkdir()
    entries = []
    for row in rows:
        name = row["sticker_id"].removesuffix(".png")
        (frames / name).mkdir()
        path = frames / name / "frame_000.png"
        Image.new("RGBA", (12, 18), (30, 70, 90, 127)).save(path)
        entries.append({"sticker_id": row["sticker_id"],
                        "frames": [{"path": f"{name}/frame_000.png",
                                    "sha256": cap.hash_stream(path)}]})
    (frames / "frames_manifest.json").write_text(json.dumps({
        "source_sample_sha256": cap.hash_stream(sample),
        "extraction": "app.inbound_media.extract_inbound_frames FRAME_COUNT=3",
        "frames": entries,
    }))
    return sample, frames


def test_frozen_sources_and_sheet_dimensions(tmp_path):
    sample, frames = fixture(tmp_path)
    source = cap.sources(sample, frames)
    assert len(source) == 48
    one = tmp_path / "one.png"
    cap.montage(source[0][1], one)
    with Image.open(one) as im:
        assert im.size == (512, 512)
    three = tmp_path / "three.png"
    cap.montage(source[1][1] * 3, three)
    with Image.open(three) as im:
        assert im.size == (1536, 512)
    with pytest.raises(ValueError, match="existing"):
        cap.montage(source[0][1], one)


def test_changed_frame_rejected_before_any_inference(tmp_path):
    sample, frames = fixture(tmp_path)
    first = next(frames.glob("*/frame_000.png"))
    first.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        cap.sources(sample, frames)


def test_mismatched_media_identity_rejected(tmp_path):
    sample, frames = fixture(tmp_path)
    manifest = frames / "frames_manifest.json"
    data = json.loads(manifest.read_text())
    data["frames"][0]["sticker_id"] = data["frames"][1]["sticker_id"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="order"):
        cap.sources(sample, frames)


def test_runtime_checks_all_three_sha_and_executable(monkeypatch, tmp_path):
    files = [tmp_path / name for name in ("binary", "model", "mmproj")]
    for p in files:
        p.write_bytes(b"test")
    digest = hashlib.sha256(b"test").hexdigest()
    for var in ("RUNNER_SHA256", "MODEL_SHA256", "MMPROJ_SHA256"):
        monkeypatch.setattr(cap, var, digest)
    files[0].chmod(0o700)
    assert cap.validate_runtime(*files)["model"] == digest
    files[1].write_bytes(b"other")
    with pytest.raises(ValueError, match="fingerprint"):
        cap.validate_runtime(*files)



def test_public_caption_resume_does_not_send_queries_or_overwrite(monkeypatch, tmp_path):
    base = tmp_path / "public"
    base.mkdir()
    sample, frames = fixture(base)
    out = tmp_path / "20261027-public-vlm-caption-v1"
    monkeypatch.setattr(cap, "validate_runtime", lambda *_args: {"model": "pinned"})
    calls = []

    def fake_runner(binary, model, mmproj, image):
        calls.append(image.name)
        return {"exit_code": 0, "fields": {
            "visual_scene": "cat", "emotion": "calm",
            "conversational_intent": "hello", "humor_context": "uncertain",
        }}
    args = (sample, frames, out, base / "cli", base / "model", base / "mmproj")
    one = cap.generate(*args, limit=2, runner=fake_runner)
    assert one == {"new_ok": 2, "new_invalid": 0, "existing": 0}
    first = out / "captions" / "123456789000.json"
    first_bytes = first.read_bytes()
    assert cap.generate(*args, limit=4, runner=fake_runner) == {
        "new_ok": 2, "new_invalid": 0, "existing": 2
    }
    assert len(calls) == 4
    assert first_bytes == first.read_bytes()
    assert "cat waving" not in (out / "protocol.json").read_text()
    with pytest.raises(ValueError, match="contract"):
        (out / "protocol.json").write_text("{}")
        cap.generate(*args, limit=5, runner=fake_runner)


def test_invalid_vlm_output_is_retained_not_replaced(monkeypatch, tmp_path):
    base = tmp_path / "public"
    base.mkdir()
    sample, frames = fixture(base)
    out = tmp_path / "20261027-public-vlm-caption-v1"
    monkeypatch.setattr(cap, "validate_runtime", lambda *_args: {"model": "pinned"})
    args = (sample, frames, out, base / "cli", base / "model", base / "mmproj")
    assert cap.generate(*args, limit=1, runner=lambda *_args: {
        "exit_code": 0, "fields": None
    })["new_invalid"] == 1
    assert cap.generate(*args, limit=1, runner=lambda *_args: 1)["existing"] == 1
    one = next((out / "captions").glob("*.json"))
    assert json.loads(one.read_text())["state"] == "invalid"
