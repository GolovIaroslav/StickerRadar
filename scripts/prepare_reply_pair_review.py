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
import tempfile
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.generate_caption_shadow import make_image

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


def _thumbnail(path: Path, tmp: Path, cache: dict) -> Image.Image:
    if path not in cache:
        result = tmp / f"media-{len(cache):03d}.png"
        make_image(path, result)
        with Image.open(result) as im:
            cache[path] = ImageOps.contain(
                im.convert("RGB"), (440, 385), Image.Resampling.LANCZOS,
            ).copy()
    return cache[path]


def _pair_png(left: Image.Image, right: Image.Image, target: Path) -> None:
    canvas = Image.new("RGB", (940, 470), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 23)
    except OSError:
        font = ImageFont.load_default()
    for x, title, image in ((14, "ВХОД", left), (484, "ОТВЕТ", right)):
        draw.rectangle((x, 52, x + 442, 451), fill="#f1f2f3", outline="#68757b", width=2)
        draw.text((x + 10, 12), title, font=font, fill="#162329")
        canvas.paste(image, (x + (442 - image.width) // 2, 52 + (399 - image.height) // 2))
    canvas.save(target, optimize=True)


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
                left = _thumbnail(media_path(source), tmp, cache)
                items = []
                for reply in group["candidate_ids"]:
                    counter += 1
                    digest = hashlib.sha256(
                        f"{seed}:{source}:{reply}:{counter}".encode(),
                    ).hexdigest()[:8]
                    code = f"M-{counter:03d}-{digest}"
                    _pair_png(left, _thumbnail(media_path(reply), tmp, cache),
                              images / f"{code}.png")
                    items.append({"media_code": code, "image": f"images/{code}.png", "grade": None})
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
