"""Public benchmark download cannot overwrite data or fetch unselected files."""
import json

import pytest

from scripts.download_public_stickerqueries_subset import download, verify_sample

REV = "c28a358226990ef183703bb3797c2b4c5b59e73c"


def data():
    items = [
        {"sticker_id": f"{123456789000+i}.{ext}", "format": ext, "queries": ["thank you", "thanks"]}
        for i, ext in enumerate(["png"] * 16 + ["gif"] * 16 + ["webm"] * 16)
    ]
    return {
        "study": "public-stickerqueries-human-english-target-retrieval-v1",
        "source": "metchee/sticker-queries",
        "source_revision": REV,
        "selected_queries": 96,
        "items": items,
    }


def fixture(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(data()))
    return path, tmp_path / "assets"


def test_download_pinned_media_atomic_and_reject_overwrite(tmp_path):
    sample, output = fixture(tmp_path)
    called = []
    def fake_download(url):
        called.append(url)
        if url.endswith(".png"):
            return b"\x89PNG\r\n\x1a\nrest"
        if url.endswith(".gif"):
            return b"GIF89arest"
        return b"\x1a\x45\xdf\xa3rest"
    manifest = download(sample, output, fake_download)
    assert len(called) == 48
    assert all(REV in url and "/stickers/" in url for url in called)
    assert len(manifest["files"]) == 48
    assert manifest["total_bytes"] > 0
    assert (output / "files_manifest.json").exists()
    assert (output.stat().st_mode & 0o777) == 0o700
    assert len(list(output.glob("*.png"))) == 16
    with pytest.raises(ValueError, match="fresh"):
        download(sample, output, fake_download)


def test_download_failure_leaves_no_output(tmp_path):
    sample, output = fixture(tmp_path)
    with pytest.raises(ValueError, match="binary payload"):
        download(sample, output, lambda _url: b"not-image")
    assert not output.exists()
    assert not list(tmp_path.glob(".public-stickers-*"))


def test_sample_has_no_path_escape_or_missing_queries():
    doc = data()
    doc["items"][0]["sticker_id"] = "../danger.gif"
    with pytest.raises(ValueError, match="Unsafe"):
        verify_sample(doc)
    doc = data()
    doc["items"][3]["queries"] = ["one"]
    with pytest.raises(ValueError, match="incomplete"):
        verify_sample(doc)



def test_large_public_gallery_supported_without_changing_pilot_schema(tmp_path):
    from scripts.download_public_stickerqueries_subset import verify_sample
    from scripts.prepare_public_gallery_stress import REVISION, SOURCE_SHA256
    def item(i, fmt, target):
        record = {"sticker_id": f"{101000000000+i}.{fmt}", "format": fmt}
        if target:
            record["queries"] = [f"query one {i}", f"query two {i}"]
        return record
    targets = [item(i,fmt,True) for fmt,n in (("png",0),("gif",16),("webm",32)) for i in range(n,n+16)]
    distractors = [item(i,fmt,False) for fmt,n in (("png",48),("gif",80),("webm",112)) for i in range(n,n+32)]
    mid = [x for fmt in ("png","gif","webm") for x in [row for row in distractors if row["format"]==fmt][:16]]
    rest = [x for fmt in ("png","gif","webm") for x in [row for row in distractors if row["format"]==fmt][16:]]
    doc = {"study":"public-stickerqueries-unseen-gallery-growth-v1",
           "source":"metchee/sticker-queries",
           "revision":REVISION,"source_sha256":SOURCE_SHA256,
           "excluded_previous_pilot":[f"{200000000000+i}.png" for i in range(48)],
           "gallery_sizes":[48,96,144],"queries":96,
           "targets":targets,"distractors":mid+rest}
    assert len(verify_sample(doc))==144
    doc["distractors"][0]["queries"]=["bad","leak"]
    with pytest.raises(ValueError,match="Distractors"):
        verify_sample(doc)
