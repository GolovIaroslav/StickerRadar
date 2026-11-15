"""Prepare an offline blinded comparison of source stickers and reply candidates.

Read-only SQLite input; all outputs stay under the requested new folder.
Human grades are deliberately absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.generate_caption_shadow import composite, sampled_tgs

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "scripts" / "offline_grading.html"
REVIEW_PROMPT = "Насколько ПРАВЫЙ стикер подходит как смешной ответ на ЛЕВЫЙ?"


def select_pairs(baseline: dict, contrastive: dict, *,
                 seed: int = 20261027, heldout: int = 4,
                 active_ids: set[int] | None = None) -> list[dict]:
    """Freeze candidate selection before humans see any rankings or labels."""
    rng = random.Random(seed)
    sources = baseline["sources"]
    known = [s for s in sources if s["kind"] != "unseen"]
    unseen = [s for s in sources if s["kind"] == "unseen"]
    if not known or len(unseen) < heldout:
        raise ValueError("Need known regressions and enough ungraded sources")
    by_id = {row["id"]: row for row in contrastive["rows"]}
    chosen = known + unseen[:heldout]
    rng.shuffle(chosen)
    output = []
    for item in chosen:
        source = int(item["id"])
        if source not in by_id:
            raise ValueError(f"No contrastive output for {source}")
        if active_ids is not None and source not in active_ids:
            raise ValueError(f"Source is not active: {source}")
        def eligible(mid: int) -> bool:
            return mid != source and (active_ids is None or mid in active_ids)
        original = list(dict.fromkeys(int(mid) for mid in item["baseline_ids"] if eligible(mid)))
        shadow = list(dict.fromkeys(int(mid) for mid in by_id[source]["contrastive_top10"] if eligible(mid)))
        picked = list(dict.fromkeys([*original[:2], *shadow[:1]]))
        tail = [mid for mid in original[2:10] if mid not in picked]
        if tail:
            picked.append(rng.choice(tail))
        for mid in [*original, *shadow]:
            if len(picked) >= 4:
                break
            if mid not in picked:
                picked.append(mid)
        if len(picked) != 4:
            raise ValueError(f"Not enough candidate replies for {source}")
        rng.shuffle(picked)
        output.append({
            "source_id": source, "source_kind": item["kind"],
            "candidate_ids": picked,
            "baseline_ids": original, "shadow_ids": shadow,
        })
    return output


def _media_frames(path: Path, temp: Path, cache: dict[Path, list[Image.Image]]) -> list[Image.Image]:
    """Decode up to 12 evenly spaced frames. WebM timestamps may be misleading."""
    if path not in cache:
        images: list[Image.Image] = []
        suffix = path.suffix.lower()
        if suffix in (".webm", ".mp4"):
            # A previous video may fail before entering cache. Use a fresh
            # directory, or subsequent files collide with its temp filename.
            out = Path(tempfile.mkdtemp(prefix="video-", dir=temp))
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-select_streams",
                 "v:0", "-show_entries", "stream=nb_read_frames", "-of",
                 "default=noprint_wrappers=1:nokey=1", str(path)],
                capture_output=True, text=True, timeout=20, check=False,
            )
            try:
                total = int(probe.stdout.strip())
            except ValueError:
                total = 0
            stride = max(1, round((total - 1) / 11)) if total > 1 else 1
            command = [
                "ffmpeg", "-nostdin", "-v", "error", "-threads", "2",
                "-i", str(path), "-vf",
                f"select='not(mod(n,{stride}))',scale=440:385:force_original_aspect_ratio=decrease",
                "-fps_mode", "passthrough", "-frames:v", "12",
                str(out / "frame-%03d.png"),
            ]
            processed = subprocess.run(command, capture_output=True, timeout=45, check=False)
            filenames = sorted(out.glob("frame-*.png"))
            if (
                (processed.returncode or not filenames)
                and suffix == ".webm"
                and b"invalid color space" in (processed.stderr or b"").lower()
            ):
                # Some VP9 sticker bitstreams contain reserved color metadata.
                # Repair metadata in a temporary stream copy; never touch
                # the original media or re-encode frames.
                repaired = out / "vp9-color-metadata.webm"
                repair = subprocess.run(
                    ["ffmpeg", "-nostdin", "-y", "-v", "error",
                     "-i", str(path), "-map", "0:v:0",
                     "-c:v", "copy", "-bsf:v",
                     "vp9_metadata=color_space=bt709", str(repaired)],
                    capture_output=True, timeout=45, check=False,
                )
                if repair.returncode == 0 and repaired.is_file():
                    retry = command.copy()
                    retry[retry.index("-i") + 1] = str(repaired)
                    processed = subprocess.run(
                        retry, capture_output=True, timeout=45, check=False,
                    )
                    filenames = sorted(out.glob("frame-*.png"))
            if processed.returncode or not filenames:
                raise ValueError(f"Cannot decode video preview: {path.name}")
            for frame in filenames:
                with Image.open(frame) as image:
                    images.append(ImageOps.contain(composite(image), (440, 385)).copy())
        elif suffix == ".tgs":
            out = temp / f"tgs-{len(cache):03d}"
            out.mkdir()
            for frame in sampled_tgs(path, out):
                with Image.open(frame) as image:
                    images.append(ImageOps.contain(composite(image), (440, 385)).copy())
        else:
            with Image.open(path) as image:
                count = max(1, getattr(image, "n_frames", 1))
                indexes = sorted({round(i * (count - 1) / min(count - 1, 11))
                                  for i in range(min(count, 12))}) if count > 1 else [0]
                for index in indexes:
                    image.seek(index)
                    images.append(ImageOps.contain(composite(image), (440, 385)).copy())
        if not images:
            raise ValueError(f"No readable frames for {path.name}")
        # Some short WebM stickers contain one actual frame despite a video flag.
        # Repeated identical frames are not presented as motion.
        first = images[0].tobytes()
        cache[path] = images if any(f.tobytes() != first for f in images[1:]) else images[:1]
    return cache[path]


def _pair_canvas(left: Image.Image, right: Image.Image) -> Image.Image:
    canvas = Image.new("RGB", (940, 470), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Regular.ttf", 23)
        labels = ("ВХОД", "ОТВЕТ")
    except OSError:
        font = ImageFont.load_default()
        labels = ("SOURCE", "REPLY")
    for x, label, frame in ((14, labels[0], left), (484, labels[1], right)):
        draw.rectangle((x, 52, x + 442, 451), fill="#f1f2f3", outline="#68757b", width=2)
        draw.text((x + 10, 12), label, font=font, fill="#162329")
        canvas.paste(frame, (x + (442 - frame.width) // 2, 52 + (399 - frame.height) // 2))
    return canvas


def _pair_preview(left: list[Image.Image], right: list[Image.Image],
                  still: Path, motion: Path) -> bool:
    """Always save a poster; save an animated WebP only when content moves."""
    _pair_canvas(left[0], right[0]).save(still, optimize=True)
    count = max(len(left), len(right))
    if count == 1:
        return False
    frames = [
        _pair_canvas(left[min(len(left) - 1, i * len(left) // count)],
                     right[min(len(right) - 1, i * len(right) // count)])
        for i in range(count)
    ]
    frames[0].save(
        motion, format="WEBP", save_all=True, append_images=frames[1:],
        duration=160, loop=0, quality=78, method=3,
    )
    return True


def prepare_packet(db_path: Path, baseline: dict, contrastive: dict,
                   template: Path, output_dir: Path, *,
                   seed: int = 20261027, heldout: int = 4) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    # A saved embedding does not imply that a sticker/GIF remains in the
    # collection. Exclude former pack contents and unsaved GIFs before grading.
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as read_db:
        read_db.execute("PRAGMA query_only=ON")
        active_ids = {
            int(row[0]) for row in read_db.execute(
                """SELECT id FROM media_items
                   WHERE (media_kind='gif' AND is_saved_gif=1)
                      OR (media_kind!='gif' AND
                          (is_installed=1 OR is_favorite=1 OR is_recent=1))"""
            )
        }
    selected = select_pairs(
        baseline, contrastive, seed=seed, heldout=heldout, active_ids=active_ids,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    images = output_dir / "images"
    images.mkdir()
    animations = output_dir / "animations"
    animations.mkdir()
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    locations = {}

    def media_path(mid: int) -> Path:
        if mid not in locations:
            row = conn.execute("SELECT local_path FROM media_items WHERE id=?", (mid,)).fetchone()
            if row is None or not row["local_path"]:
                raise ValueError(f"Media path missing for {mid}")
            src = Path(row["local_path"])
            if not src.is_file():
                raise FileNotFoundError(src)
            locations[mid] = src
        return locations[mid]

    queries, key = [], []
    try:
        with tempfile.TemporaryDirectory(prefix="reply-preview-", dir=output_dir) as td:
            tmp = Path(td)
            cache = {}
            counter = 0
            for source_index, group in enumerate(selected, 1):
                source = group["source_id"]
                left = _media_frames(media_path(source), tmp, cache)
                items = []
                for reply in group["candidate_ids"]:
                    counter += 1
                    digest = hashlib.sha256(
                        f"{seed}:{source}:{reply}:{counter}".encode(),
                    ).hexdigest()[:8]
                    code = f"M-{counter:03d}-{digest}"
                    animated = _pair_preview(
                        left, _media_frames(media_path(reply), tmp, cache),
                        images / f"{code}.png", animations / f"{code}.webp",
                    )
                    item = {"media_code": code, "image": f"images/{code}.png", "grade": None}
                    if animated:
                        item["animation"] = f"animations/{code}.webp"
                    items.append(item)
                    key.append({
                        "media_code": code, "source_id": source, "reply_id": reply,
                        "source_kind": group["source_kind"],
                        "baseline_rank": (
                            group["baseline_ids"].index(reply) + 1
                            if reply in group["baseline_ids"] else None
                        ),
                        "contrastive_rank": (
                            group["shadow_ids"].index(reply) + 1
                            if reply in group["shadow_ids"] else None
                        ),
                    })
                queries.append({"query_code": f"R-{source_index:03d}",
                                "query": REVIEW_PROMPT, "items": items})
    finally:
        conn.close()

    for reviewer in ("A", "B"):
        data = {
            "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
            "reviewer": reviewer, "grading_scale": [0, 1, 2, 3],
            "queries": queries,
        }
        (output_dir / f"reviewer_{reviewer}_EMPTY.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    page = template.read_text(encoding="utf-8")
    translations = {
        "StickerRadar / Relevance review": "StickerRadar / Проверка ответок",
        "Judge a sticker against its search query. One image at a time. Fully offline.":
            "Оценка пары: входящий стикер слева, ответ справа. Только локальные файлы.",
        "How relevant is this image to the search query?":
            "Насколько ответ справа смешной и уместный?",
        "<strong>0</strong>Not relevant": "<strong>0</strong>Неуместно",
        "<strong>1</strong>Weak match": "<strong>1</strong>Связано, но не смешно",
        "<strong>2</strong>Good match": "<strong>2</strong>Подходящий ответ",
        "<strong>3</strong>Exact match": "<strong>3</strong>Смешно и точно",
    }
    for old, new in translations.items():
        if old not in page:
            raise ValueError(f"Template changed: {old}")
        page = page.replace(old, new, 1)
    (output_dir / "review.html").write_text(page, encoding="utf-8")
    private = {"seed": seed, "ungraded": True,
               "method": "Six known + first N seeded random sources, two baseline, one shadow, one baseline-tail candidate; shuffled",
               "pairs": key}
    (output_dir / "private-selection-key.json").write_text(
        json.dumps(private, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return {"sources": len(queries), "pairs": len(key),
            "distinct_media": len(locations), "folder": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--contrastive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.heldout <= 20:
        parser.error("--heldout must be 1..20")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    contrastive = json.loads(args.contrastive.read_text(encoding="utf-8"))
    print(json.dumps(prepare_packet(
        args.db, baseline, contrastive, TEMPLATE, args.out,
        heldout=args.heldout,
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
