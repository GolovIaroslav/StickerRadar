"""
app/preview.py — extract preview PNG frames from downloaded media.

Output convention:
    data/previews/{media_id}/frame_000.png
    data/previews/{media_id}/frame_001.png
    data/previews/{media_id}/frame_002.png

Supported formats:
    .webp (static)  → 1 frame  (pos 0.5)
    .tgs            → FRAME_COUNT frames via the safe python-lottie Cairo renderer
    .webm/.mp4/.gif → FRAME_COUNT frames via ffmpeg
"""
from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from app import config, db

_BG = (255, 255, 255)
_warned: set[str] = set()


def _frame_positions(n: int) -> list[float]:
    """Return n evenly-spaced positions in (0, 1). n=1 → [0.5], n=5 → [0.1…0.9]."""
    if n <= 1:
        return [0.5]
    return [(i + 0.5) / n for i in range(n)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _preview_dir(media_id: int) -> Path:
    d = config.PREVIEWS_DIR / str(media_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def delete_previews(media_id: int) -> int:
    """Delete the preview PNG directory for a media item. Returns bytes freed."""
    import shutil
    d = config.PREVIEWS_DIR / str(media_id)
    if not d.exists():
        return 0
    freed = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    shutil.rmtree(d, ignore_errors=True)
    return freed


def _composite(img: Image.Image) -> Image.Image:
    """Flatten transparency onto white background."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGB", img.size, _BG)
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def _img_size(path: Path) -> tuple[int, int] | tuple[None, None]:
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except Exception:
        return None, None


def _valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def _probe_duration(src: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        if "ffprobe" not in _warned:
            _warned.add("ffprobe")
            print("WARNING: ffprobe not found — all video frames will be extracted from t=0 (install ffprobe for correct seek positions)")
        return None
    try:
        r = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(src),
            ],
            capture_output=True, text=True, timeout=15,
        )
        val = r.stdout.strip()
        return float(val) if val else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Format-specific extractors
# Return list of (frame_pos, output_path) for frames that were produced.
# ---------------------------------------------------------------------------

def _extract_webp(row: sqlite3.Row) -> list[tuple[float, Path]]:
    src = Path(row["local_path"])
    out = _preview_dir(row["id"]) / "frame_000.png"
    with Image.open(src) as img:
        try:
            img.seek(0)
        except EOFError:
            pass
        _composite(img).save(out)
    return [(0.0, out)]


def _probe_frame_count(src: Path) -> int | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-count_frames", "-select_streams",
             "v:0", "-show_entries", "stream=nb_read_frames",
             "-of", "default=noprint_wrappers=1:nokey=1", str(src)],
            capture_output=True, text=True, timeout=20, check=False,
        )
        count = int(result.stdout.strip())
        return count if result.returncode == 0 and count > 0 else None
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


def _decode_video_by_frame_number(
    src: Path, out_dir: Path, ffmpeg: str, total: int,
) -> tuple[list[tuple[float, Path]], bool]:
    count = min(max(1, config.FRAME_COUNT), total)
    indices = (
        [round(i * (total - 1) / (count - 1)) for i in range(count)]
        if count > 1 else [0]
    )
    positions = [index / max(1, total - 1) for index in indices]
    selection = "+".join(f"eq(n,{i})" for i in indices)
    command = [
        ffmpeg, "-nostdin", "-y", "-v", "error", "-threads", "2",
        "-i", str(src), "-vf",
        f"select='{selection}',scale=512:512:force_original_aspect_ratio=decrease",
        "-fps_mode", "passthrough", "-frames:v", str(len(indices)),
        "-start_number", "0", str(out_dir / "frame_%03d.png"),
    ]
    try:
        proc = subprocess.run(command, capture_output=True, timeout=35, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return [], False
    if proc.returncode:
        error = proc.stderr.decode(errors="replace").lower()
        return [], "invalid color space" in error
    frames = []
    for pos, idx in zip(positions, range(len(indices)), strict=True):
        path = out_dir / f"frame_{idx:03d}.png"
        if path.is_file() and path.stat().st_size and _valid_image(path):
            frames.append((pos, path))
    return frames, False


def _decode_video_frames(
    src: Path, out_dir: Path, ffmpeg: str,
) -> tuple[list[tuple[float, Path]], bool]:
    duration = _probe_duration(src)
    if duration is None or duration < 0.1:
        count = _probe_frame_count(src)
        if count:
            frames, invalid = _decode_video_by_frame_number(src, out_dir, ffmpeg, count)
            if frames or invalid:
                return frames, invalid
    positions = _frame_positions(config.FRAME_COUNT)
    results: list[tuple[float, Path]] = []
    invalid_color_space = False
    for i, pos in enumerate(positions):
        out = out_dir / f"frame_{i:03d}.png"
        ts = (duration * pos) if duration else 0.0
        cmd = [
            ffmpeg, "-y",
            "-ss", str(ts),
            "-i", str(src),
            "-frames:v", "1",
            "-vf", "scale=512:512:force_original_aspect_ratio=decrease",
            str(out),
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=30, check=True)
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or b"").decode(errors="replace").strip()
            if "invalid color space" in stderr.lower():
                invalid_color_space = True
                break
            if stderr:
                print(f"    ffmpeg [{src.name}] frame {i}: {stderr[:200]}")
        except subprocess.TimeoutExpired:
            print(f"    ffmpeg [{src.name}] frame {i}: timed out")
        if out.exists() and out.stat().st_size > 0 and _valid_image(out):
            results.append((pos, out))
        elif i == 0:
            # fallback: first frame, no seek
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-i", str(src), "-frames:v", "1", str(out)],
                    capture_output=True, timeout=30, check=True,
                )
                if out.exists() and out.stat().st_size > 0 and _valid_image(out):
                    results.append((pos, out))
            except subprocess.CalledProcessError as exc:
                stderr = (exc.stderr or b"").decode(errors="replace").strip()
                if stderr:
                    print(f"    ffmpeg [{src.name}] fallback: {stderr[:200]}")
            except subprocess.TimeoutExpired:
                print(f"    ffmpeg [{src.name}] fallback: timed out")
    return results, invalid_color_space


def _extract_video(row: sqlite3.Row, ffmpeg: str) -> list[tuple[float, Path]]:
    src = Path(row["local_path"])
    out_dir = _preview_dir(row["id"])
    frames, invalid_color_space = _decode_video_frames(src, out_dir, ffmpeg)
    if frames or not invalid_color_space or src.suffix.lower() != ".webm":
        return frames

    # Some VP9 stickers carry a reserved color-space flag, which FFmpeg
    # rejects when converting to PNG. Patch only the bitstream metadata in
    # a temporary copy (no re-encoding and no modifications to the source).
    with tempfile.TemporaryDirectory(prefix="stickerradar-vp9-") as tmp:
        repaired = Path(tmp) / "color-space.webm"
        try:
            subprocess.run(
                [
                    ffmpeg, "-y", "-nostdin", "-loglevel", "error",
                    "-i", str(src), "-map", "0:v:0",
                    "-c:v", "copy", "-bsf:v", "vp9_metadata=color_space=bt709",
                    str(repaired),
                ],
                capture_output=True, timeout=30, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            print(f"    ffmpeg [{src.name}]: VP9 color-space fallback failed: {exc}")
            return frames
        repaired_frames, _ = _decode_video_frames(repaired, out_dir, ffmpeg)
        return repaired_frames


def _load_tgs_renderer():
    """Load the non-native TGS renderer used by the production preview pipeline."""
    try:
        from lottie.exporters.cairo import export_png
        from lottie.parsers.tgs import parse_tgs
    except ImportError:
        return None
    return parse_tgs, export_png


def _normalize_scalar_keyframes(node: object) -> int:
    """Repair scalar starts in animated keyframes for older python-lottie."""
    count = 0
    if isinstance(node, dict):
        start = node.get("s")
        if (
            isinstance(node.get("t"), (int, float))
            and not isinstance(node["t"], bool)
            and isinstance(start, (int, float))
            and not isinstance(start, bool)
        ):
            node["s"] = [start]
            count += 1
        for value in node.values():
            count += _normalize_scalar_keyframes(value)
    elif isinstance(node, list):
        for value in node:
            count += _normalize_scalar_keyframes(value)
    return count


def _load_scalar_tgs_animation(src: Path):
    """Parse nonstandard scalar keyframes without patching lottie globals."""
    from lottie.objects.animation import Animation

    with gzip.open(src, "rb") as stream:
        payload = stream.read(8 * 1024 * 1024 + 1)
    if len(payload) > 8 * 1024 * 1024:
        raise ValueError("TGS JSON exceeds the 8 MiB compatibility limit")
    data = json.loads(payload)
    count = _normalize_scalar_keyframes(data)
    print(f"    python-lottie [{src.name}]: normalized {count} scalar keyframes")
    return Animation.load(data)


def _extract_tgs_lottie(row: sqlite3.Row) -> list[tuple[float, Path]]:
    renderer = _load_tgs_renderer()
    if renderer is None:
        print("    python-lottie is unavailable; cannot render animated sticker previews")
        return []

    parse_tgs, export_png = renderer
    src = Path(row["local_path"])
    out_dir = _preview_dir(row["id"])
    try:
        try:
            animation = parse_tgs(str(src))
        except TypeError as exc:
            if "NVector()" not in str(exc):
                raise
            animation = _load_scalar_tgs_animation(src)
        # python-lottie parses unknown layer types into a generic Layer
        # without matte_mode. Its SVG exporter then crashes on that layer,
        # even when the remaining artwork is fully renderable.
        layers = getattr(animation, "layers", None)
        if layers is not None:
            renderable = [layer for layer in layers if hasattr(layer, "matte_mode")]
            if len(renderable) != len(layers):
                if not renderable:
                    return []
                print(
                    f"    python-lottie [{src.name}]: ignoring "
                    f"{len(layers) - len(renderable)} unsupported layer(s)"
                )
                animation.layers = renderable
        start = float(getattr(animation, "in_point", 0.0))
        end = float(getattr(animation, "out_point", start))
        if end <= start:
            return []
        positions = _frame_positions(config.FRAME_COUNT)
        results: list[tuple[float, Path]] = []
        for i, pos in enumerate(positions):
            out = out_dir / f"frame_{i:03d}.png"
            frame = start + pos * (end - start)
            export_png(animation, str(out), frame=frame)
            if out.exists() and out.stat().st_size > 0 and _valid_image(out):
                results.append((pos, out))
        return results
    except Exception as exc:
        print(f"    python-lottie [{src.name}]: {exc}")
        return []


def _extract_tgs(row: sqlite3.Row) -> list[tuple[float, Path]]:
    return _extract_tgs_lottie(row)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_previews(row: sqlite3.Row, ffmpeg: str) -> None:
    """Extract frames for one media item and update DB. Never raises."""
    media_id: int = row["id"]
    local_path_str: str | None = row["local_path"]

    if not local_path_str:
        db.mark_preview_failed(media_id, "no local_path")
        return

    src = Path(local_path_str)
    if not src.exists():
        db.mark_preview_failed(media_id, f"file not found: {src.name}")
        return

    try:
        suffix = src.suffix.lower()
        fmt: str | None = row["sticker_format"]
        mime: str = row["mime_type"] or ""

        if fmt == "static" or suffix == ".webp":
            frames = _extract_webp(row)
        elif fmt == "animated" or suffix == ".tgs":
            frames = _extract_tgs(row)
        elif fmt == "video" or suffix in (".webm", ".mp4", ".gif") or "video" in mime:
            frames = _extract_video(row, ffmpeg)
        else:
            # unknown — try Pillow as best-effort
            frames = _extract_webp(row)

        if not frames:
            db.mark_preview_failed(media_id, "no frames extracted")
            return

        # Regenerating a preview must not cascade-delete old model vectors.
        # The explicit FRAME_COUNT reindex path already clears incompatible rows.
        db.delete_frames_outside_count(media_id, len(frames))

        for idx, (pos, path) in enumerate(frames):
            w, h = _img_size(path)
            db.upsert_frame(
                media_id=media_id,
                frame_index=idx,
                frame_pos=pos,
                preview_path=str(path),
                width=w,
                height=h,
            )

        db.mark_preview_ok(media_id)

    except Exception as exc:
        db.mark_preview_failed(media_id, str(exc)[:500])
