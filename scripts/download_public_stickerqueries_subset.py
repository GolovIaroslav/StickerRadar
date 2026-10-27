"""Download ONLY a pre-frozen small public StickerQueries subset.

Official source: https://huggingface.co/datasets/metchee/sticker-queries
Uses a pinned upstream commit, explicit byte caps, and atomic local staging.
No private Telegram sticker or other local data is uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

MAX_FILE = 8 * 1024 * 1024
MAX_TOTAL = 96 * 1024 * 1024
SIGNATURE = {"png": b"\x89PNG\r\n\x1a\n", "gif": b"GIF", "webm": b"\x1a\x45\xdf\xa3"}


def verify_sample(sample: dict) -> list[dict]:
    if sample.get("study") != "public-stickerqueries-human-english-target-retrieval-v1":
        raise ValueError("Wrong frozen study")
    items = sample.get("items")
    if not isinstance(items, list) or len(items) != 48 or sample.get("selected_queries") != 96:
        raise ValueError("Unexpected or modified selection")
    ids = set()
    for item in items:
        name, fmt = item["sticker_id"], item["format"]
        if not re.fullmatch(r"[0-9]{10,22}\.(png|gif|webm)", name) or fmt != name.rsplit(".", 1)[-1]:
            raise ValueError("Unsafe public asset path")
        if name in ids or len(item.get("queries", [])) != 2:
            raise ValueError("Nonunique or incomplete selected media")
        ids.add(name)
    return items


def fetch_asset(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "StickerRadar-public-benchmark/1.0"})
    with urllib.request.urlopen(request, timeout=35) as response:
        return response.read(MAX_FILE + 1)


def download(sample_file: Path, output: Path, fetch=fetch_asset) -> dict:
    if not sample_file.is_file() or output.exists() or output.parent != sample_file.parent:
        raise ValueError("Expected frozen input and a fresh adjacent output folder")
    raw_sample = sample_file.read_bytes()
    sample = json.loads(raw_sample)
    items = verify_sample(sample)
    revision = sample["source_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Upstream dataset revision must be a full SHA")
    if sample["source"] != "metchee/sticker-queries":
        raise ValueError("Unexpected upstream repository")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".public-stickers-", dir=output.parent))
    os.chmod(stage, 0o700)
    files, used = [], 0
    try:
        for idx, item in enumerate(items, 1):
            name, fmt = item["sticker_id"], item["format"]
            url = (
                f"https://huggingface.co/datasets/metchee/sticker-queries/"
                f"resolve/{revision}/stickers/{name}"
            )
            payload = fetch(url)
            if not isinstance(payload, bytes) or len(payload) > MAX_FILE or not payload.startswith(SIGNATURE[fmt]):
                raise ValueError(f"Unexpected binary payload for {name}")
            used += len(payload)
            if used > MAX_TOTAL:
                raise ValueError("Public experiment byte budget exceeded")
            with (stage / name).open("xb") as stream:
                stream.write(payload)
            files.append({"sticker_id": name, "size_bytes": len(payload),
                          "sha256": hashlib.sha256(payload).hexdigest()})
            if idx % 12 == 0:
                print(f"downloaded public media {idx}/{len(items)}, {used / 1048576:.1f} MiB", flush=True)
        manifest = {
            "study": sample["study"], "status": "PINNED_PUBLIC_MEDIA_LOCAL_ONLY",
            "sample_sha256": hashlib.sha256(raw_sample).hexdigest(),
            "upstream_revision": revision, "files": files, "total_bytes": used,
        }
        (stage / "files_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError("Output appeared during download")
        stage.rename(output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = download(a.sample.resolve(), a.output.resolve())
    print(json.dumps({"files": len(data["files"]), "bytes": data["total_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
