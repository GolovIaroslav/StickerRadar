"""The review pool has every candidate at either position up to 30, no target injection."""
from __future__ import annotations

import pytest

from scripts.prepare_text_rescue_review import freeze_changed


def frozen_fixture():
    baseline = {"study": "mixed-depth-recall-v1", "snapshot_sha256": "abc", "queries": []}
    report = {"study": "text-retrieval-tail-rescue-v1", "snapshot_sha256": "abc", "rows": []}
    old = list(range(1, 51))
    changed = old[:10] + [999] + old[10:49]
    for n in range(78):
        query = f"sample {n}"
        ref = {
            "query": query, "family": "text", "lang": "en",
            "target_id": 10000 + n, "top50": old,
        }
        row = {
            **{k: ref[k] for k in ("query", "family", "lang", "target_id")},
            "routed": n == 0,
            "modes": {"original": {"top50": old}, "tail_10_30": {
                "top50": changed if n == 0 else old,
            }},
        }
        baseline["queries"].append(ref)
        report["rows"].append(row)
    return report, baseline


def test_changed_pool_exact_without_oracle_label():
    report, baseline = frozen_fixture()
    changes, ids = freeze_changed(report, baseline)
    assert len(changes) == 1
    assert changes[0]["key"] == "Q-001"
    assert changes[0]["baseline_ids_private"] == list(range(1, 31))
    assert changes[0]["rescue_ids_private"][:11] == list(range(1, 11)) + [999]
    assert ids == set(range(1, 31)) | {999}
    assert report["rows"][0]["target_id"] not in ids
    assert "target_id_private" not in changes[0]


@pytest.mark.parametrize("mutation", ("identity", "baseline", "first10", "unrouted", "snapshot"))
def test_frozen_guard_rejects_invalid_inputs(mutation):
    report, baseline = frozen_fixture()
    if mutation == "identity":
        report["rows"][0]["query"] = "tampered"
    elif mutation == "baseline":
        report["rows"][0]["modes"]["original"]["top50"] = list(range(2, 52))
    elif mutation == "first10":
        report["rows"][0]["modes"]["tail_10_30"]["top50"][:2] = [2, 1]
    elif mutation == "unrouted":
        report["rows"][0]["routed"] = False
    else:
        report["snapshot_sha256"] = "wrong"
    with pytest.raises(ValueError):
        freeze_changed(report, baseline)


def test_unchanged_queries_cannot_be_selected():
    report, baseline = frozen_fixture()
    report["rows"][0]["modes"]["tail_10_30"]["top50"] = list(range(1, 51))
    with pytest.raises(ValueError, match="No changed"):
        freeze_changed(report, baseline)



def test_packet_is_blinded_empty_disjoint_and_atomic(tmp_path, monkeypatch):
    import json
    import sqlite3
    from pathlib import Path

    from scripts.eval_vlm_caption_shadow import hash_file
    from scripts.prepare_text_rescue_review import create

    root = tmp_path / "project"
    media = root / "data/media/stickers/static/source.webp"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"existing-private-image")
    snapshot = root / "data/diagnostics/snapshot.sqlite"
    snapshot.parent.mkdir(parents=True)
    with sqlite3.connect(snapshot) as conn:
        conn.execute("CREATE TABLE media_items (id INTEGER PRIMARY KEY,local_path TEXT)")
        conn.executemany("INSERT INTO media_items VALUES (?,?)",
                         [(mid, str(media)) for mid in [*range(1, 51), 999]])
    report, baseline = frozen_fixture()
    baseline["snapshot_sha256"] = hash_file(snapshot)
    report["snapshot_sha256"] = hash_file(snapshot)
    basefile = root / "baseline.json"
    basefile.write_text(json.dumps(baseline), encoding="utf-8")
    report["baseline_sha256"] = hash_file(basefile)
    sourcefile = root / "rescue.json"
    sourcefile.write_text(json.dumps(report), encoding="utf-8")
    def local_render(_source: Path, dest: Path) -> int:
        dest.write_bytes(b"private-png-test")
        return 1
    monkeypatch.setattr("scripts.prepare_text_rescue_review.make_image", local_render)
    out = root / "data/diagnostics/blind"
    result = create(root, snapshot, basefile, sourcefile, out)
    assert result["queries_changed"] == 1
    assert result["unique_media"] == 31
    assert result["total_grades_per_reviewer"] == 31
    assert len(list((out / "images").glob("*.png"))) == 31
    html = (out / "review.html").read_text(encoding="utf-8")
    assert "Fully offline" in html
    assert "connect-src 'none'" in html
    assert (out.stat().st_mode & 0o777) == 0o700
    private = json.loads((out / "mapping_PRIVATE.json").read_text())
    assert private["changed_queries"][0]["baseline_ids_private"] == list(range(1, 31))
    assert private["changed_queries"][0]["rescue_ids_private"][10] == 999
    assert "target_id_private" not in (out / "mapping_PRIVATE.json").read_text()
    for name in ("A", "B"):
        form = json.loads((out / f"reviewer_{name}_EMPTY.json").read_text())
        assert form["stage"] == "INDEPENDENT_HUMAN_GRADES_EMPTY"
        assert len(form["queries"]) == 1
        assert len(form["queries"][0]["items"]) == 31
        assert all(card["grade"] is None for card in form["queries"][0]["items"])
        public = (out / f"reviewer_{name}_cards.md").read_text()
        assert "source.webp" not in public and "target_id" not in public
        assert (out / f"reviewer_{name}_EMPTY.json").stat().st_mode & 0o777 == 0o600
    assert not list(out.parent.glob(".blind-building-*"))
    with pytest.raises(FileExistsError):
        create(root, snapshot, basefile, sourcefile, out)


def test_previews_failure_cleans_only_new_own_staging_dir(tmp_path, monkeypatch):
    import json
    import sqlite3

    from scripts.eval_vlm_caption_shadow import hash_file
    from scripts.prepare_text_rescue_review import create

    root = tmp_path / "project"
    media = root / "data/media/source.webp"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"private-image")
    snap = root / "data/diagnostics/snapshot.sqlite"
    snap.parent.mkdir(parents=True)
    with sqlite3.connect(snap) as conn:
        conn.execute("CREATE TABLE media_items (id INTEGER PRIMARY KEY,local_path TEXT)")
        conn.executemany("INSERT INTO media_items VALUES (?,?)",
                         [(mid, str(media)) for mid in [*range(1, 51), 999]])
    report, baseline = frozen_fixture()
    report["snapshot_sha256"] = baseline["snapshot_sha256"] = hash_file(snap)
    basefile, sourcefile = root / "baseline.json", root / "report.json"
    basefile.write_text(json.dumps(baseline))
    report["baseline_sha256"] = hash_file(basefile)
    sourcefile.write_text(json.dumps(report))
    monkeypatch.setattr("scripts.prepare_text_rescue_review.make_image",
                        lambda source, dest: (_ for _ in ()).throw(RuntimeError("decode")))
    destination = root / "data/diagnostics/review"
    with pytest.raises(RuntimeError, match="decode"):
        create(root, snap, basefile, sourcefile, destination)
    assert not destination.exists()
    assert not list(destination.parent.glob(".review-building-*"))
    assert media.read_bytes() == b"private-image"
