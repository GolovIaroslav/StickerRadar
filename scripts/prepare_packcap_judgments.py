"""Prepare query-blinded graded judgments for every cap3/cap6 top10 difference.

The old queries are assistant-curated; only future independent relevance ratings
can be human evidence. Private Telegram media never leave this local host.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file
from scripts.generate_caption_shadow import make_image

SEED = 20261026


def freeze_changed(report: dict) -> tuple[list[dict], set[int]]:
    if report.get("study") != "mixed-pack-cap-ablation-v1" or report["baseline_drift_count"]:
        raise ValueError("Expected stable, verified pack-cap ablation")
    if len(report["queries"]) != 78:
        raise ValueError("Expected exact frozen 78-query study")
    changed, media = [], set()
    for index, row in enumerate(report["queries"], 1):
        cap3, cap6 = (row["by_cap"][str(cap)]["top10"] for cap in (3, 6))
        if not cap3 or not cap6 or max(map(len, (cap3, cap6))) > 10:
            raise ValueError("Unexpected top10 shape")
        if len(cap3) != len(set(cap3)) or len(cap6) != len(set(cap6)):
            raise ValueError("Duplicate ranked candidate")
        if cap3 == cap6:
            continue
        pool = sorted(set(cap3) | set(cap6))
        media.update(pool)
        changed.append({
            "key": f"Q-{index:03d}", "query": row["query"],
            "family": row["family"], "lang": row["lang"],
            "target_id_private": row["target_id"],
            "cap3_ids_private": cap3, "cap6_ids_private": cap6,
            "pool_ids_private": pool,
        })
    if not changed:
        raise ValueError("No altered ranking found")
    return changed, media


def blank_card(query: dict, codes: dict[int, str], seed: int) -> dict:
    pool = [codes[mid] for mid in query["pool_ids_private"]]
    random.Random(seed).shuffle(pool)
    return {
        "query_code": query["key"], "query": query["query"],
        "items": [
            {"media_code": code, "image": f"images/{code}.png", "grade": None}
            for code in pool
        ],
    }


def create(root: Path, db: Path, ablation: Path, outdir: Path) -> dict:
    if outdir.exists():
        raise FileExistsError("Review packet exists; refusing overwrite")
    report = json.loads(ablation.read_text(encoding="utf-8"))
    if report["snapshot_sha256"] != hash_file(db):
        raise ValueError("Review snapshot does not match frozen ablation")
    queries, media = freeze_changed(report)
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Corrupted SQLite snapshot")
        locations = {}
        for mid in sorted(media):
            found = conn.execute(
                "SELECT local_path FROM media_items WHERE id=?", (mid,)
            ).fetchone()
            if not found or not found[0] or not Path(found[0]).is_file():
                raise FileNotFoundError(f"Frozen candidate media unavailable: {mid}")
            locations[mid] = Path(found[0]).resolve()

    rng = random.Random(SEED)
    codes = {
        mid: f"M-{i:03d}-{rng.getrandbits(32):08x}"
        for i, mid in enumerate(sorted(media), 1)
    }
    outdir.mkdir(parents=True, mode=0o700)
    images = outdir / "images"
    images.mkdir(mode=0o700)
    fileinfo = {}
    for n, mid in enumerate(sorted(media), 1):
        image = images / f"{codes[mid]}.png"
        frames = make_image(locations[mid], image)
        fileinfo[str(mid)] = {
            "blind_code": codes[mid], "source_sha256": hash_file(locations[mid]),
            "image_sha256": hash_file(image), "source_path": str(locations[mid]),
            "sampled_frames": frames,
        }
        if n % 30 == 0:
            print(f"rendered {n}/{len(media)}", flush=True)

    mapping = {
        "stage": "PRIVATE_DO_NOT_GIVE_TO_REVIEWERS",
        "source_ablation_sha256": hash_file(ablation),
        "snapshot_sha256": hash_file(db),
        "seed": SEED, "total_queries": len(report["queries"]),
        "changed_queries": len(queries), "queries": queries, "media": fileinfo,
    }
    (outdir / "mapping_PRIVATE.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for reviewer, offset in (("A", 41), ("B", 73)):
        order = queries.copy()
        random.Random(SEED + offset).shuffle(order)
        cards = [
            blank_card(q, codes, SEED + offset + i * 7919)
            for i, q in enumerate(order)
        ]
        public = {
            "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
            "reviewer": reviewer, "grading_scale": [0, 1, 2, 3],
            "queries": cards,
        }
        (outdir / f"reviewer_{reviewer}_EMPTY.json").write_text(
            json.dumps(public, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        page = ["# StickerRadar: независимая оценка", ""]
        for card in cards:
            page.extend([
                f"## {card['query_code']}",
                f"**Запрос:** {card['query']}", "",
            ])
            for item in card["items"]:
                page.extend([
                    f"### {item['media_code']}",
                    f"![{item['media_code']}]({item['image']})", "",
                ])
        (outdir / f"reviewer_{reviewer}_cards.md").write_text(
            "\n".join(page), encoding="utf-8"
        )
    (outdir / "README.md").write_text(
        "# Оценка результатов поиска StickerRadar\n\n"
        "Это **пустой** слепой пакет: человека пока никто не заменял.\n"
        "Каждый независимый рецензент открывает только свой reviewer_*_cards.md\n"
        "и работает с КОПИЕЙ соответствующего reviewer_*_EMPTY.json.\n"
        "Для каждой картинки поставьте grade 0 (не относится к запросу),\n"
        "1 (слабое совпадение), 2 (хорошее), 3 (отличное) и не меняйте остальное.\n"
        "Судите по смыслу поискового запроса и видимому содержимому, не по ID.\n"
        "Стилистически похожая или повторяющаяся картинка не автоматически 3.\n"
        "Не открывайте mapping_PRIVATE.json, исходную SQLite и предыдущий A/B;\n"
        "не обсуждайте ответы между рецензентами до завершения обоих файлов.\n\n"
        "Отобраны ВСЕ запросы, где top10 при pack-cap 3 и 6 различаются.\n"
        "У остальных запросов вклад в разницу DCG/nDCG всегда равен нулю.\n"
        "Пул содержит объединение top10 обоих вариантов; здесь нет скрытой\n"
        "подсказки правильного ID, текущего ранга или того, какой лимит использован.\n"
        "Все исходные поисковые запросы ранее составлял ассистент, это не\n"
        "репрезентативный человеческий корпус. Приватные изображения не\n"
        "загружайте в интернет. Файлы исходной БД не изменялись.\n",
        encoding="utf-8",
    )
    return {
        "queries_total": len(report["queries"]),
        "queries_changed": len(queries),
        "unique_media": len(media),
        "graded_items_per_reviewer": sum(len(q["pool_ids_private"]) for q in queries),
        "path": str(outdir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "db-snapshot", "ablation", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root, db, ablation, output = (
        args.project_root.resolve(), args.db_snapshot.resolve(),
        args.ablation.resolve(), args.output_dir.resolve()
    )
    if not str(output).startswith(str(root / "data/diagnostics") + os.sep):
        parser.error("Outputs must stay inside private diagnostics directory")
    if Path(os.environ.get("DB_PATH", "")).resolve() != db:
        parser.error("Must point DB_PATH to read-only snapshot")
    result = create(root, db, ablation, output)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
