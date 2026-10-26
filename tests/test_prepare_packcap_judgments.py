"""Blind pack-cap packet: no oracle IDs, no rankings, no implicit grades."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.prepare_packcap_judgments import blank_card, create, freeze_changed


def fixture_ablation(changed: bool = True):
    queries = []
    for i in range(78):
        a = [1, 2, 3, 4]
        b = [1, 3, 4, 5] if changed and i == 0 else a.copy()
        queries.append({
            "family": "visual", "lang": "en", "target_id": 2,
            "query": f"animal query {i}",
            "by_cap": {"3": {"top10": a}, "6": {"top10": b}},
        })
    return {
        "study": "mixed-pack-cap-ablation-v1", "baseline_drift_count": 0,
        "queries": queries,
    }


def test_only_changed_top10_without_oracle_injected():
    changed, media = freeze_changed(fixture_ablation())
    assert len(changed) == 1
    assert media == {1, 2, 3, 4, 5}
    q = changed[0]
    assert q["key"] == "Q-001"
    assert q["cap3_ids_private"] == [1, 2, 3, 4]
    assert q["cap6_ids_private"] == [1, 3, 4, 5]
    assert q["pool_ids_private"] == [1, 2, 3, 4, 5]
    assert q["target_id_private"] == 2
    # The source returned a target but the selection NEVER inserts it.
    no_target = fixture_ablation()
    no_target["queries"][0]["target_id"] = 10000
    assert 10000 not in freeze_changed(no_target)[1]


def test_source_contract_and_duplicate_guard():
    bad = fixture_ablation()
    bad["baseline_drift_count"] = 1
    with pytest.raises(ValueError, match="stable"):
        freeze_changed(bad)
    bad = fixture_ablation(changed=False)
    with pytest.raises(ValueError, match="No altered"):
        freeze_changed(bad)
    bad = fixture_ablation()
    bad["queries"][0]["by_cap"]["6"]["top10"] = [1, 1]
    with pytest.raises(ValueError, match="Duplicate"):
        freeze_changed(bad)


def test_blank_card_hides_raw_ids_and_rankings():
    q = freeze_changed(fixture_ablation())[0][0]
    codes = {i: f"M-{i*37}" for i in range(1, 6)}
    a = blank_card(q, codes, 7)
    b = blank_card(q, codes, 7)
    assert a == b
    assert a["query_code"] == "Q-001"
    assert sorted(item["media_code"] for item in a["items"]) == sorted(codes.values())
    assert all(item["grade"] is None for item in a["items"])
    assert all("rank" not in item and "id" not in item for item in a["items"])
    assert "target_id_private" not in a
    assert "cap3_ids_private" not in a
    assert "cap6_ids_private" not in a


def test_create_packet_keeps_mapping_private(tmp_path: Path, monkeypatch):
    project = tmp_path / "project"
    db = project / "snapshot.sqlite"
    project.mkdir()
    source = project / "source.webp"
    source.write_bytes(b"fixture image")
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE media_items (id INTEGER PRIMARY KEY, local_path TEXT)")
        conn.executemany("INSERT INTO media_items VALUES (?, ?)",
                         [(i, str(source)) for i in range(1, 6)])
    from scripts.eval_vlm_caption_shadow import hash_file
    ablation = project / "ablation.json"
    report = fixture_ablation()
    report["snapshot_sha256"] = hash_file(db)
    ablation.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(
        "scripts.prepare_packcap_judgments.make_image",
        lambda source, dest: (dest.write_bytes(b"fakepng") and 1),
    )
    outdir = project / "data/diagnostics/test"
    result = create(project, db, ablation, outdir)
    assert result["queries_changed"] == 1
    assert result["unique_media"] == 5
    assert result["graded_items_per_reviewer"] == 5
    assert len(list((outdir / "images").glob("*.png"))) == 5
    map_text = (outdir / "mapping_PRIVATE.json").read_text()
    assert "target_id_private" in map_text
    for name in ("A", "B"):
        path = outdir / f"reviewer_{name}_EMPTY.json"
        content = path.read_text()
        payload = json.loads(content)
        assert payload["stage"] == "UNREVIEWED_BLIND_GRADED_PACKET"
        assert len(payload["queries"]) == 1
        assert all(x["grade"] is None for x in payload["queries"][0]["items"])
        for private in ("target_id_private", "cap3_ids_private",
                        "cap6_ids_private", "source_path"):
            assert private not in content
    with pytest.raises(FileExistsError):
        create(project, db, ablation, outdir)
