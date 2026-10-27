"""Local VLM caption probe on frozen PUBLIC StickerQueries frames only.

Captions are generated from images without any retrieval-query text or labels.
The existing Qwen2-VL llama.cpp runner owns inference and never uses cloud APIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image

from scripts.download_public_stickerqueries_subset import verify_sample
from scripts.eval_public_stickerqueries_crossmodal import hash_stream
from scripts.generate_caption_shadow import PROMPT, composite, run_model

MODEL_SHA256 = "4ef095263343fc1237e8ca879790bb262bcf209f082e0a9bfce219b7ece55e8b"
MMPROJ_SHA256 = "05cc3ae461a7b6aa4023312ccab549ecab77cf8677efee04f049fcbab55b8bc3"
RUNNER_SHA256 = "ee865681b598cd6faf2fdda8bd981be942053e5f1b0664015427b79a4a87d4a5"


def sources(sample_file: Path, frames_dir: Path) -> list[tuple[str, list[Path]]]:
    sample = json.loads(sample_file.read_text(encoding="utf-8"))
    records = verify_sample(sample)
    manifest = json.loads((frames_dir / "frames_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("source_sample_sha256") != hash_stream(sample_file)
            or manifest.get("extraction") != "app.inbound_media.extract_inbound_frames FRAME_COUNT=3"):
        raise ValueError("Public source identity or frame policy changed")
    frames = manifest.get("frames")
    if not isinstance(frames, list) or len(frames) != len(records):
        raise ValueError("Incomplete public frame manifest")
    output = []
    root = frames_dir.resolve()
    for original, rendered in zip(records, frames, strict=True):
        if original["sticker_id"] != rendered["sticker_id"]:
            raise ValueError("Frame and frozen target order changed")
        paths = []
        for item in rendered["frames"]:
            file = (frames_dir / item["path"]).resolve()
            if not file.is_relative_to(root) or not file.is_file():
                raise ValueError("Unsafe or missing public frame")
            if file.parent.name != Path(original["sticker_id"]).stem:
                raise ValueError("Frame cross-media identity mismatch")
            if hash_stream(file) != item["sha256"]:
                raise ValueError("Public frame bytes changed")
            paths.append(file)
        if not 1 <= len(paths) <= 3:
            raise ValueError("Expected one to three frames per item")
        output.append((original["sticker_id"], paths))
    return output


def montage(paths: list[Path], destination: Path) -> None:
    """Use the existing model's white-backdrop preprocessor without losing frames."""
    if not 1 <= len(paths) <= 3 or destination.exists():
        raise ValueError("Bad montage size or existing output")
    multi = len(paths) > 1
    width = 1536 if multi else 512
    image = Image.new("RGB", (width, 512), "white")
    for index in range(3 if multi else 1):
        with Image.open(paths[min(index, len(paths) - 1)]) as current:
            panel = composite(current)
        x = index * 512 + (512 - panel.width) // 2
        y = (512 - panel.height) // 2
        image.paste(panel, (x, y))
    image.save(destination)


def validate_runtime(binary: Path, model: Path, mmproj: Path) -> dict[str, str]:
    expected = ((binary, RUNNER_SHA256), (model, MODEL_SHA256), (mmproj, MMPROJ_SHA256))
    if any(not file.is_file() or hash_stream(file) != digest for file, digest in expected):
        raise ValueError("VLM runtime/model fingerprint changed")
    if not os.access(binary, os.X_OK):
        raise ValueError("VLM runner is not executable")
    return {
        "binary": RUNNER_SHA256, "model": MODEL_SHA256, "mmproj": MMPROJ_SHA256,
        "prompt": hashlib.sha256(PROMPT.encode()).hexdigest(),
    }



def generate(sample: Path, frames: Path, outdir: Path,
             binary: Path, model: Path, mmproj: Path, *,
             limit: int = 48, runner=run_model) -> dict:
    if not 1 <= limit <= 48 or outdir.name != "20261027-public-vlm-caption-v1":
        raise ValueError("Bounded public experiment only")
    if outdir.parent != sample.parent.parent:
        raise ValueError("VLM results must stay beside the public dataset study")
    entries = sources(sample, frames)
    artifact_hashes = validate_runtime(binary, model, mmproj)
    protocol = {
        "study": "public-stickerqueries-query-blind-vlm-caption-v1",
        "source_sample_sha256": hash_stream(sample),
        "frame_manifest_sha256": hash_stream(frames / "frames_manifest.json"),
        "model_contract": artifact_hashes,
        "model_prompt": PROMPT,
        "models_see": "image pixels only; zero query strings or answer labels",
        "count": len(entries),
    }
    protocol_path = outdir / "protocol.json"
    if outdir.exists():
        if not protocol_path.is_file() or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Existing public VLM study has a different input contract")
    else:
        outdir.mkdir(mode=0o700)
        (outdir / "images").mkdir(mode=0o700)
        (outdir / "captions").mkdir(mode=0o700)
        with protocol_path.open("x", encoding="utf-8") as file:
            json.dump(protocol, file, indent=2)
            file.write("\n")
        os.chmod(protocol_path, 0o600)
    totals = {"new_ok": 0, "new_invalid": 0, "existing": 0}
    for i, (media, paths) in enumerate(entries[:limit], 1):
        stem = Path(media).stem
        png = outdir / "images" / f"{stem}.png"
        result_path = outdir / "captions" / f"{stem}.json"
        if png.exists():
            if not png.is_file():
                raise ValueError("Expected generated PNG file")
            image_hash = hash_stream(png)
        else:
            montage(paths, png)
            os.chmod(png, 0o600)
            image_hash = hash_stream(png)
        if result_path.exists():
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if previous.get("image_sha256") != image_hash or previous.get("media") != media:
                raise ValueError("Previous caption no longer matches the frozen image")
            totals["existing"] += 1
            continue
        answer = runner(binary, model, mmproj, png)
        fields = answer.get("fields")
        state = "ok" if isinstance(fields, dict) and all(
            isinstance(fields.get(name), str) for name in (
                "visual_scene", "emotion", "conversational_intent", "humor_context"
            )
        ) else "invalid"
        result = {
            "media": media, "image_sha256": image_hash,
            "source_frames": len(paths),
            "state": state, "prediction": answer,
        }
        with result_path.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.chmod(result_path, 0o600)
        totals["new_ok" if state == "ok" else "new_invalid"] += 1
        if i <= 3 or i % 8 == 0:
            print(f"Public local VLM {i}/{limit} state={state}", flush=True)
    print(json.dumps(totals), flush=True)
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("sample", "frames", "output", "binary", "model", "mmproj"):
        parser.add_argument("--" + item, required=True, type=Path)
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    generate(args.sample.resolve(), args.frames.resolve(), args.output.resolve(),
             args.binary.resolve(), args.model.resolve(), args.mmproj.resolve(),
             limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
