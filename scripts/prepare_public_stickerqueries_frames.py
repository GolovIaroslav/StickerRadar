"""Build comparable 1-3 frame previews for the pinned public sticker sample.

Uses the same local frame extractor as StickerRadar's inbound-media path.
Never reads or changes private Telegram media or the production SQLite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from scripts.download_public_stickerqueries_subset import verify_sample


def prepare(sample_path: Path, assets: Path, output: Path, extract_fn) -> dict:
    if not sample_path.is_file() or not (assets / "files_manifest.json").is_file():
        raise FileNotFoundError("Pinned sample and downloaded public assets required")
    if output.exists() or output.parent != sample_path.parent:
        raise ValueError("Frame output must be a fresh adjacent directory")
    source = sample_path.read_bytes()
    sample = json.loads(source)
    selected = verify_sample(sample)
    downloaded = json.loads((assets / "files_manifest.json").read_text())
    if (downloaded["sample_sha256"] != hashlib.sha256(source).hexdigest()
            or downloaded["upstream_revision"] != sample.get("source_revision", sample.get("revision"))):
        raise ValueError("Public media does not match frozen queries")
    known = {row["sticker_id"]: row for row in downloaded["files"]}
    if set(known) != {row["sticker_id"] for row in selected}:
        raise ValueError("Missing or extra downloaded media")

    stage = Path(tempfile.mkdtemp(prefix=".public-frames-", dir=output.parent))
    os.chmod(stage, 0o700)
    rows = []
    try:
        for index, item in enumerate(selected, 1):
            name = item["sticker_id"]
            src = assets / name
            if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != known[name]["sha256"]:
                raise ValueError(f"Public binary changed: {name}")
            frame_dir = stage / src.stem
            paths = extract_fn(src, frame_dir)
            if not 1 <= len(paths) <= 3:
                raise ValueError(f"Expected at most three sampled frames: {name}")
            for path in paths:
                if path.parent != frame_dir or not path.is_file():
                    raise ValueError("Frame extractor returned a file outside study")
            rows.append({
                "sticker_id": name,
                "frames": [{
                    "path": f"{src.stem}/{path.name}",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                } for path in paths],
            })
            if index % 12 == 0:
                print(f"public frame extraction {index}/{len(selected)}", flush=True)
        manifest = {
            "study": sample["study"],
            "source_sample_sha256": hashlib.sha256(source).hexdigest(),
            "asset_manifest_sha256": hashlib.sha256(
                (assets / "files_manifest.json").read_bytes()
            ).hexdigest(),
            "frames": rows,
            "frame_count": sum(len(row["frames"]) for row in rows),
            "extraction": "app.inbound_media.extract_inbound_frames FRAME_COUNT=3",
        }
        (stage / "frames_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists():
            raise FileExistsError("Output appeared during extraction")
        stage.rename(output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from app import config
    from app.inbound_media import extract_inbound_frames
    if config.FRAME_COUNT != 3:
        p.error("Explicit FRAME_COUNT=3 required for this frozen study")
    result = prepare(a.sample.resolve(), a.assets.resolve(), a.output.resolve(),
                     extract_inbound_frames)
    print(json.dumps({"stickers": len(result["frames"]), "frames": result["frame_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
