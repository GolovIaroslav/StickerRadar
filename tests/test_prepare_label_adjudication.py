"""The disputed label gets a neutral, strictly empty human grading packet."""
from __future__ import annotations

import json
import sqlite3

import pytest

from scripts.prepare_label_adjudication import make_packet


def sources(tmp_path):
    root = tmp_path / "StickerRadar"
    media = root / "data/media/stickers/video/one.webm"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"unmodified local video bytes")
    db = tmp_path / "snapshot.sqlite"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE media_items (id INTEGER PRIMARY KEY, local_path TEXT)")
        con.execute("INSERT INTO media_items VALUES(681, ?)", (str(media),))
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([
        {"id": 681, "en": "I feel terrible and need cheering up"}
    ]))
    output = root / "data/diagnostics/single-label-test"
    return root, media, db, corpus, output


def test_unreviewed_blind_packet_and_immutability(tmp_path, monkeypatch):
    root, media, db, corpus, output = sources(tmp_path)
    monkeypatch.setattr("scripts.prepare_label_adjudication.make_image",
                        lambda source, dest: (dest.write_bytes(b"preview") and 3))
    result = make_packet(root, corpus, db, 681, output)
    assert result["status"] == "UNREVIEWED"
    assert (output.stat().st_mode & 0o777) == 0o700
    source = json.loads((output / "mapping_PRIVATE.json").read_text())
    assert source["target_id_private"] == 681
    assert source["preview_frames"] == 3
    assert (output / "review.html").is_file()
    assert media.read_bytes() == b"unmodified local video bytes"
    for name in ("A", "B"):
        form = json.loads((output / f"reviewer_{name}_EMPTY.json").read_text())
        assert form["reviewer"] == name
        assert form["queries"][0]["query"] == "I feel terrible and need cheering up"
        assert form["queries"][0]["items"][0]["grade"] is None
        assert "681" not in (output / f"reviewer_{name}_EMPTY.json").read_text()
    with pytest.raises(FileExistsError):
        make_packet(root, corpus, db, 681, output)


def test_no_output_after_render_failure(tmp_path, monkeypatch):
    root, media, db, corpus, output = sources(tmp_path)
    def fail(_source, _dest):
        raise RuntimeError("failed synthetic ffmpeg")
    monkeypatch.setattr("scripts.prepare_label_adjudication.make_image", fail)
    with pytest.raises(RuntimeError, match="synthetic ffmpeg"):
        make_packet(root, corpus, db, 681, output)
    assert not output.exists()
    assert not list(output.parent.glob(".adjudication-build-*"))
    assert media.read_bytes() == b"unmodified local video bytes"


def test_wrong_target_is_rejected(tmp_path):
    root, _, db, corpus, output = sources(tmp_path)
    with pytest.raises(ValueError, match="absent"):
        make_packet(root, corpus, db, 999, output)
    assert not output.exists()
