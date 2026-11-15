from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from PIL import Image

from scripts.prepare_reply_pair_review import TEMPLATE, prepare_packet, select_pairs


def example_data():
    baselines = {
        "sources": [
            {"id": 101, "kind": "known_sad", "baseline_ids": [201, 202, 203, 204, 205, 206]},
            {"id": 102, "kind": "known_absurd", "baseline_ids": [202, 201, 204, 203, 206, 205]},
            {"id": 103, "kind": "unseen", "baseline_ids": [205, 206, 201, 204, 202, 203]},
        ],
    }
    contrastive = {
        "rows": [
            {"id": 101, "contrastive_top10": [206, 205, 204]},
            {"id": 102, "contrastive_top10": [205, 206, 204]},
            {"id": 103, "contrastive_top10": [202, 201, 203]},
        ],
    }
    return baselines, contrastive


def test_pair_selection_reproducible_distinct_ungraded():
    baseline, contrastive = example_data()
    a = select_pairs(baseline, contrastive, heldout=1)
    b = select_pairs(baseline, contrastive, heldout=1)
    assert a == b
    assert {x["source_id"] for x in a} == {101, 102, 103}
    assert all(len(x["candidate_ids"]) == len(set(x["candidate_ids"])) == 4 for x in a)
    assert all(x["source_id"] not in x["candidate_ids"] for x in a)


def test_reply_packet_contains_source_reply_images_and_no_invented_grades(tmp_path):
    baseline, contrastive = example_data()
    database = tmp_path / "synthetic.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute(
            "CREATE TABLE media_items("
            "id INTEGER PRIMARY KEY, local_path TEXT, media_kind TEXT DEFAULT 'sticker',"
            "is_installed INTEGER DEFAULT 1, is_favorite INTEGER DEFAULT 0,"
            "is_recent INTEGER DEFAULT 0, is_saved_gif INTEGER DEFAULT 0)"
        )
        for media_id in range(101, 104):
            p = tmp_path / f"source-{media_id}.png"
            Image.new("RGB", (15, 15), (media_id, 10, 30)).save(p)
            conn.execute("INSERT INTO media_items(id,local_path) VALUES (?,?)", (media_id, str(p)))
        for media_id in range(201, 207):
            p = tmp_path / f"reply-{media_id}.png"
            Image.new("RGB", (15, 15), (10, media_id, 50)).save(p)
            conn.execute("INSERT INTO media_items(id,local_path) VALUES (?,?)", (media_id, str(p)))
        conn.execute(
            "UPDATE media_items SET media_kind='gif', is_saved_gif=0 WHERE id=205",
        )
    checksum = hashlib.sha256(database.read_bytes()).hexdigest()
    destination = tmp_path / "new-packet"
    result = prepare_packet(
        database, baseline, contrastive, TEMPLATE, destination, heldout=1,
    )
    assert result["sources"] == 3
    assert result["pairs"] == 12
    assert hashlib.sha256(database.read_bytes()).hexdigest() == checksum

    a = json.loads((destination / "reviewer_A_EMPTY.json").read_text())
    b = json.loads((destination / "reviewer_B_EMPTY.json").read_text())
    assert a["stage"] == b["stage"] == "UNREVIEWED_BLIND_GRADED_PACKET"
    assert a["reviewer"] == "A" and b["reviewer"] == "B"
    assert a["grading_scale"] == [0, 1, 2, 3]
    assert len(a["queries"]) == 3
    all_items = [item for query in a["queries"] for item in query["items"]]
    assert len(all_items) == 12
    assert all(item["grade"] is None for item in all_items)
    assert all(item["image"].startswith("images/M-") for item in all_items)
    assert all((destination / item["image"]).is_file() for item in all_items)
    with Image.open(destination / all_items[0]["image"]) as img:
        assert img.size == (940, 470)
    private = json.loads((destination / "private-selection-key.json").read_text())
    assert len(private["pairs"]) == 12
    assert all(pair["reply_id"] != 205 for pair in private["pairs"])
    assert "source_id" not in json.dumps(a)
    assert "reply_id" not in json.dumps(a)
    assert "Оценка пары" in (destination / "review.html").read_text()


def test_reviewer_folder_must_be_new(tmp_path):
    baseline, contrastive = example_data()
    folder = tmp_path / "already-existing"
    folder.mkdir()
    try:
        prepare_packet(
            tmp_path / "absent.sqlite", baseline, contrastive, TEMPLATE, folder, heldout=1,
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("Overwriting an existing review would destroy unexported grades")



def test_pair_selection_filters_inactive_media_before_review():
    baseline, contrastive = example_data()
    active = {101, 102, 103, 201, 202, 203, 204, 206}
    groups = select_pairs(baseline, contrastive, heldout=1, active_ids=active)
    assert all(x["source_id"] in active for x in groups)
    assert all(set(x["candidate_ids"]) <= active for x in groups)
    assert all(205 not in x["candidate_ids"] for x in groups)
    for group in groups:
        assert group["baseline_ids"][0] in active
        assert group["shadow_ids"][0] in active


def test_review_uses_motion_preview_for_real_multiframe_video(tmp_path):
    """One moving WebM should animate; unrelated PNGs stay static."""
    import shutil
    import subprocess

    import pytest

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg tools unavailable")

    baseline, contrastive = example_data()
    source_video = tmp_path / "motion.webm"
    run = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi",
            "-i", "testsrc2=size=96x96:rate=12:duration=1",
            "-c:v", "libvpx-vp9", "-an", str(source_video),
        ],
        capture_output=True, timeout=40, check=False,
    )
    if run.returncode != 0:
        pytest.skip("VP9 encoder unavailable")

    database = tmp_path / "db.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute(
            "CREATE TABLE media_items("
            "id INTEGER PRIMARY KEY, local_path TEXT, media_kind TEXT DEFAULT 'sticker',"
            "is_installed INTEGER DEFAULT 1, is_favorite INTEGER DEFAULT 0,"
            "is_recent INTEGER DEFAULT 0, is_saved_gif INTEGER DEFAULT 0)"
        )
        for media_id in [101, 102, 103, 201, 202, 203, 204, 205, 206]:
            file = tmp_path / f"{media_id}.png"
            Image.new("RGB", (40, 40), (media_id % 255, 10, 25)).save(file)
            if media_id == 101:
                file = source_video
            conn.execute(
                "INSERT INTO media_items(id,local_path) VALUES (?,?)",
                (media_id, str(file)),
            )
    destination = tmp_path / "motion-packet"
    prepare_packet(database, baseline, contrastive, TEMPLATE, destination, heldout=1)
    data = json.loads((destination / "reviewer_A_EMPTY.json").read_text())
    key = json.loads((destination / "private-selection-key.json").read_text())
    source_by_code = {p["media_code"]: p["source_id"] for p in key["pairs"]}
    video_items = [
        item for query in data["queries"] for item in query["items"]
        if source_by_code[item["media_code"]] == 101
    ]
    static_items = [
        item for query in data["queries"] for item in query["items"]
        if source_by_code[item["media_code"]] != 101
    ]
    assert len(video_items) == 4
    assert all(item.get("animation", "").startswith("animations/M-") for item in video_items)
    assert all("animation" not in item for item in static_items)
    for item in video_items:
        with Image.open(destination / item["animation"]) as animation:
            assert animation.n_frames >= 2
            animation.seek(0)
            before = animation.convert("RGB").tobytes()
            animation.seek(animation.n_frames - 1)
            after = animation.convert("RGB").tobytes()
            assert before != after
        with Image.open(destination / item["image"]) as poster:
            assert poster.size == (940, 470)


def test_single_frame_webm_is_not_treated_as_motion(tmp_path):
    import shutil
    import subprocess

    import pytest

    from scripts.prepare_reply_pair_review import _media_frames, _pair_preview

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg tools unavailable")

    video = tmp_path / "one-frame.webm"
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi",
         "-i", "color=c=blue:s=96x96:r=30", "-frames:v", "1",
         "-c:v", "libvpx-vp9", "-an", str(video)],
        capture_output=True, timeout=40, check=False,
    )
    if result.returncode != 0:
        pytest.skip("VP9 encoder unavailable")

    frames = _media_frames(video, tmp_path, {})
    assert len(frames) == 1
    poster = tmp_path / "pair.png"
    animation = tmp_path / "pair.webp"
    assert not _pair_preview(frames, frames, poster, animation)
    assert poster.is_file()
    assert not animation.exists()


def test_failed_video_decode_does_not_poison_next_preview(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    from scripts import prepare_reply_pair_review as review

    bad = tmp_path / "bad.webm"
    good = tmp_path / "good.webm"
    bad.write_bytes(b"bad video")
    good.write_bytes(b"good video")

    def fake_run(command, **_kwargs):
        if command[0] == "ffprobe":
            return SimpleNamespace(stdout="3", returncode=0)
        assert command[0] == "ffmpeg"
        if str(bad) in command:
            return SimpleNamespace(returncode=1, stderr=b"broken video")
        output_dir = tmp_path / "unused"
        for field in command:
            if "frame-%03d.png" in field:
                output_dir = Path(field).parent
                break
        Image.new("RGB", (24, 24), "white").save(output_dir / "frame-000.png")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(review.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="Cannot decode video preview"):
        review._media_frames(bad, tmp_path, {})
    assert len(review._media_frames(good, tmp_path, {})) == 1


def test_video_color_metadata_repair_uses_ephemeral_copy(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import prepare_reply_pair_review as review

    src = tmp_path / "vp9-reserved.webm"
    src.write_bytes(b"original bytes must remain unchanged")
    original_hash = hashlib.sha256(src.read_bytes()).digest()
    seen_repair = []

    def fake_run(command, **_kwargs):
        if command[0] == "ffprobe":
            return SimpleNamespace(stdout="3", returncode=0)
        assert command[0] == "ffmpeg"
        if "-bsf:v" in command:
            assert str(src) in command
            repaired = Path(command[-1])
            assert repaired != src
            repaired.write_bytes(b"repaired temporary copy")
            seen_repair.append(repaired)
            return SimpleNamespace(returncode=0, stderr=b"")
        if str(src) in command:
            return SimpleNamespace(returncode=1, stderr=b"Invalid color space")
        assert any(str(f) in command for f in seen_repair)
        result_image = Path(command[-1]).parent / "frame-000.png"
        Image.new("RGB", (24, 24), "orange").save(result_image)
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(review.subprocess, "run", fake_run)
    frames = review._media_frames(src, tmp_path, {})
    assert len(frames) == 1
    assert len(seen_repair) == 1
    assert hashlib.sha256(src.read_bytes()).digest() == original_hash
