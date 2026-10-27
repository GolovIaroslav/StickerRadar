from __future__ import annotations

import hashlib
import json
import sqlite3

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
