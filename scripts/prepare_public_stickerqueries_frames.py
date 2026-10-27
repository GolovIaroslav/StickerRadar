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
import subprocess
import tempfile
from pathlib import Path

from scripts.download_public_stickerqueries_subset import verify_sample


def public_webm_frames(source: Path, destination: Path, extract_fn):
    """Retry invalid VP9 reserved color metadata only on a private study copy."""
    try:
        return extract_fn(source, destination), None
    except RuntimeError:
        if source.suffix.lower() != ".webm":
            raise
        # Short, one-frame WebMs can miss all duration-based seek positions.
        first = destination / "frame_000.png"
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source),
             "-frames:v", "1", "-vf",
             "scale=512:512:force_original_aspect_ratio=decrease", str(first)],
            capture_output=True, timeout=30, check=False,
        )
        if result.returncode == 0 and first.is_file() and first.stat().st_size:
            return [first], "first_frame"
        first.unlink(missing_ok=True)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_name,color_space", "-of", "json", str(source)],
            capture_output=True, text=True, timeout=15, check=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        if not any(stream.get("codec_name") == "vp9" and
                   stream.get("color_space") == "reserved" for stream in streams):
            raise
        fixed = destination.parent / f".{source.stem}.fixed.webm"
        try:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source),
                 "-map", "0:v:0", "-c:v", "copy", "-bsf:v",
                 "vp9_metadata=color_space=bt709", str(fixed)],
                capture_output=True, timeout=30, check=False,
            )
            if result.returncode or not fixed.is_file() or not fixed.stat().st_size:
                raise RuntimeError("VP9 metadata-only copy failed")
            paths = extract_fn(fixed, destination)
            if not paths:
                raise RuntimeError("Repaired VP9 has no decodable frames")
            return paths, "vp9_color_metadata"
        finally:
            fixed.unlink(missing_ok=True)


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
            if sample["study"] == "public-stickerqueries-unseen-gallery-growth-v1":
                paths, fallback = public_webm_frames(src, frame_dir, extract_fn)
            else:
                paths, fallback = extract_fn(src, frame_dir), None
            if not 1 <= len(paths) <= 3:
                raise ValueError(f"Expected at most three sampled frames: {name}")
            for path in paths:
                if path.parent != frame_dir or not path.is_file():
                    raise ValueError("Frame extractor returned a file outside study")
            rows.append({
                "sticker_id": name,
                "video_fallback": fallback,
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
