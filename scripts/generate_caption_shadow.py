"""Caption a frozen top-five candidate pool with a local VLM, checkpoint per item.

Read-only input media and SQLite. Only new private diagnostic images/JSON are
created. Caption model never receives target ID or query text. No model download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

from scripts.eval_vlm_caption_shadow import extract_response, hash_file

PROMPT = (
    "This is one Telegram sticker, or three consecutive sampled frames of an "
    "animation. Provide ONLY a short valid JSON object with these string keys: "
    "visual_scene, emotion, conversational_intent, humor_context. "
    "Describe exactly what you see; distinguish literal visual objects from "
    "the social reaction or message. If the reaction is ambiguous, say uncertain. "
    "Do not fabricate characters, captions, context, or text not visible."
)
FIELDS = ("visual_scene", "emotion", "conversational_intent", "humor_context")


def caption_fields(stdout: str) -> dict[str, str] | None:
    result = extract_response(stdout)
    if not result or any(not isinstance(result.get(key), str) for key in FIELDS):
        return None
    return {key: result[key].strip() for key in FIELDS}


def composite(src: Image.Image) -> Image.Image:
    src = src.convert("RGBA")
    bg = Image.new("RGB", src.size, "white")
    bg.paste(src, mask=src.getchannel("A"))
    bg.thumbnail((512, 512))
    return bg


def sampled_video(source: Path, outdir: Path) -> list[Path]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
        capture_output=True, text=True, timeout=15, check=False,
    )
    try:
        duration = max(float(probe.stdout.strip()), 0.0)
    except ValueError:
        duration = 0.0
    frames = []
    for index, pos in enumerate((0.2, 0.5, 0.8)):
        dest = outdir / f"{index}.png"
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss",
             str(duration * pos), "-i", str(source), "-frames:v", "1",
             "-vf", "scale=512:512:force_original_aspect_ratio=decrease", str(dest)],
            capture_output=True, timeout=25, check=False,
        )
        if proc.returncode == 0 and dest.is_file() and dest.stat().st_size:
            frames.append(dest)
    if not frames:
        # Some one-frame video stickers report a ~33 ms duration and have no
        # decodable frame at 20/50/80% seek. Retry t=0 without modifying media.
        dest = outdir / "fallback.png"
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source),
             "-frames:v", "1", "-vf",
             "scale=512:512:force_original_aspect_ratio=decrease", str(dest)],
            capture_output=True, timeout=25, check=False,
        )
        if proc.returncode == 0 and dest.is_file() and dest.stat().st_size:
            frames.append(dest)
    return frames


def sampled_tgs(source: Path, outdir: Path) -> list[Path]:
    from lottie.exporters.cairo import export_png
    from lottie.parsers.tgs import parse_tgs

    try:
        animation = parse_tgs(str(source))
    except TypeError as exc:
        if "NVector()" not in str(exc):
            raise
        from app.preview import _load_scalar_tgs_animation
        animation = _load_scalar_tgs_animation(source)
    layers = getattr(animation, "layers", None)
    if layers is not None:
        animation.layers = [layer for layer in layers if hasattr(layer, "matte_mode")]
        if not animation.layers:
            return []
    start = float(getattr(animation, "in_point", 0.0))
    end = float(getattr(animation, "out_point", start))
    if end <= start:
        return []
    result = []
    for index, pos in enumerate((0.2, 0.5, 0.8)):
        target = outdir / f"{index}.png"
        export_png(animation, str(target), frame=start + pos * (end - start))
        if target.is_file() and target.stat().st_size:
            result.append(target)
    return result


def make_image(source: Path, dest: Path) -> int:
    """Create a single transparent-safe image, never writing a production preview."""
    if dest.exists():
        raise FileExistsError(dest)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() in (".webp", ".png", ".jpg", ".jpeg"):
        with Image.open(source) as image:
            frame = composite(image)
            frame.save(dest)
        return 1
    with tempfile.TemporaryDirectory(prefix="frames-", dir=dest.parent) as tmp:
        outdir = Path(tmp)
        if source.suffix.lower() in (".mp4", ".webm"):
            frames = sampled_video(source, outdir)
        elif source.suffix.lower() == ".tgs":
            frames = sampled_tgs(source, outdir)
        else:
            raise ValueError(f"Unsupported local media suffix: {source.suffix}")
        if not frames:
            raise ValueError(f"No decodable frames for {source.suffix}")
        # Uniform three-panel source image, no text overlays to contaminate OCR.
        sheet = Image.new("RGB", (512 * 3, 512), "white")
        for i in range(3):
            with Image.open(frames[min(i, len(frames) - 1)]) as image:
                panel = composite(image)
            x = 512 * i + (512 - panel.width) // 2
            y = (512 - panel.height) // 2
            sheet.paste(panel, (x, y))
        sheet.save(dest)
        return len(frames)


def run_model(binary: Path, model: Path, mmproj: Path, image: Path) -> dict:
    cmd = [
        str(binary), "-m", str(model), "--mmproj", str(mmproj),
        "--image", str(image), "-p", PROMPT, "-ngl", "99",
        "--mmproj-offload", "-c", "4096", "-t", "6", "-n", "260", "--temp", "0",
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["LD_LIBRARY_PATH"] = str(binary.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                              timeout=90, check=False)
        return {
            "exit_code": proc.returncode,
            "seconds": round(time.monotonic() - start, 3),
            "raw": proc.stdout[-9000:], "stderr_tail": proc.stderr[-650:],
            "fields": caption_fields(proc.stdout) if proc.returncode == 0 else None,
        }
    except subprocess.TimeoutExpired:
        return {
            "exit_code": None, "seconds": round(time.monotonic() - start, 3),
            "raw": "", "error": "timeout 90s", "fields": None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "binary", "model", "mmproj", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed-render", action="store_true")
    args = parser.parse_args()
    manifest, binary, model, mmproj, outdir = (
        args.manifest.resolve(), args.binary.resolve(), args.model.resolve(),
        args.mmproj.resolve(), args.output_dir.resolve()
    )
    if any(not path.is_file() for path in (manifest, binary, model, mmproj)):
        parser.error("Missing input file")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    raw = manifest.read_bytes()
    data = json.loads(raw)
    if data.get("study") != "frozen-mixed-top5-caption-rerank-v1":
        parser.error("Unexpected frozen manifest")
    if outdir.exists() and not outdir.is_dir():
        parser.error("Output directory must be a directory")
    outdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    images = outdir / "images"
    captions = outdir / "captions"
    images.mkdir(mode=0o700, exist_ok=True)
    captions.mkdir(mode=0o700, exist_ok=True)
    fingerprint = {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "model_sha256": hash_file(model), "mmproj_sha256": hash_file(mmproj),
        "binary_sha256": hash_file(binary),
        "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
    }
    count = 0
    outcomes = {"ok": 0, "invalid": 0, "failed_render": 0, "skipped": 0}
    start = time.monotonic()
    for mid, meta in sorted(data["candidates"].items(), key=lambda x: int(x[0])):
        if args.limit is not None and count >= args.limit:
            break
        count += 1
        target = captions / f"{mid}.json"
        if target.exists():
            previous = json.loads(target.read_text(encoding="utf-8"))
            if previous["fingerprint"] != fingerprint:
                raise ValueError(f"Existing caption hash contract differs at {mid}")
            if not args.retry_failed_render or previous["state"] != "failed_render":
                outcomes["skipped"] += 1
                continue
            # Preserve the exact original failure before replacing only that
            # failed, uncompleted result. Hardlink is exclusive and byte exact.
            attempts = outdir / "failed-attempts"
            attempts.mkdir(mode=0o700, exist_ok=True)
            backup = attempts / f"{mid}.json"
            os.link(target, backup)
            target.unlink()
        source = Path(meta["local_path"])
        rendered = images / f"{mid}.png"
        record = {"id": int(mid), "source_suffix": source.suffix.lower(),
                  "media_kind": meta["media_kind"], "fingerprint": fingerprint}
        try:
            nframes = make_image(source, rendered) if not rendered.exists() else 0
            record["source_sha256"] = hash_file(source)
            record["image_sha256"] = hash_file(rendered)
            record["frames_extracted"] = nframes
            record.update(run_model(binary, model, mmproj, rendered))
            state = "ok" if record["fields"] is not None else "invalid"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            record.update({"exit_code": None, "fields": None, "error": str(exc)[:350]})
            state = "failed_render"
        record["state"] = state
        # Exclusive creation: never silently replace existing experimental results.
        with target.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        outcomes[state] += 1
        if count <= 3 or count % 10 == 0:
            print(f"{count}/{len(data['candidates'])} id={mid} {state} "
                  f"elapsed={round(time.monotonic()-start,1)}s", flush=True)
    print(json.dumps({"processed": count, "total": len(data["candidates"]),
                      **outcomes, "elapsed_seconds": round(time.monotonic()-start, 3),
                      "caption_dir": str(captions)}, ensure_ascii=False))
    return 0 if outcomes["failed_render"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
