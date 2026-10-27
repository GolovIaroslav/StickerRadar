"""Gallery growth uses new public human query targets and model-blind distractors."""
import csv
import hashlib
import io

import pytest

from scripts import prepare_public_gallery_stress as prep


def artificial(monkeypatch):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=["sticker_id", "labeled_queries"])
    writer.writeheader()
    fmt = ["png"] * 578 + ["gif"] * 228 + ["webm"] * 309
    for index, ext in enumerate(fmt):
        writer.writerow({
            "sticker_id": f"{1234567800000000000+index}.{ext}",
            "labeled_queries": f"image example {index}, funny sticker {index}, another scene",
        })
    raw = text.getvalue().encode("utf-8")
    monkeypatch.setattr(prep, "SOURCE_SHA256", hashlib.sha256(raw).hexdigest())
    exclude = {f"{1234567800000000000+i}.png" for i in range(48)}
    return raw, exclude


def test_frozen_sample_deterministic_and_disjoint(monkeypatch):
    raw, excluded = artificial(monkeypatch)
    a = prep.freeze(raw, excluded)
    assert prep.freeze(raw, excluded) == a
    assert len(a["targets"]) == 48
    assert len(a["distractors"]) == 96
    assert a["gallery_sizes"] == (48, 96, 144)
    ids = [row["sticker_id"] for row in a["targets"] + a["distractors"]]
    assert len(set(ids)) == 144
    assert not set(ids) & excluded
    for fmt in prep.FORMATS:
        assert sum(x["format"] == fmt for x in a["targets"]) == 16
        assert sum(x["format"] == fmt for x in a["distractors"][:48]) == 16
        assert sum(x["format"] == fmt for x in a["distractors"]) == 32
    assert all(len(row["queries"]) == 2 for row in a["targets"])
    assert all("queries" not in row for row in a["distractors"])


def test_refuse_changed_csv_and_unsafe_duplicate_ids(monkeypatch):
    raw, excluded = artificial(monkeypatch)
    with pytest.raises(ValueError, match="checksum"):
        prep.freeze(raw + b"extra", excluded)
    with pytest.raises(ValueError, match="previous 48"):
        prep.freeze(raw, set())
    malformed = raw.replace(b"1234567800000000001", b"1234567800000000000", 1)
    monkeypatch.setattr(prep, "SOURCE_SHA256", hashlib.sha256(malformed).hexdigest())
    with pytest.raises(ValueError, match="duplicate"):
        prep.freeze(malformed, excluded)
