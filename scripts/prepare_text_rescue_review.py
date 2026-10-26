"""Prepare blinded local relevance reviews for the top30 text-tail rescue experiment.

Only assistants' *queries* are reused. Media selection is the full union of
baseline and rescued top30: no target ID is added as an oracle positive.
Independent human judgments are absent until separate reviewers fill forms.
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

CUTOFF = 30
SEED = 20261027


def freeze_changed(report: dict, baseline: dict) -> tuple[list[dict], set[int]]:
    if report.get("study") != "text-retrieval-tail-rescue-v1":
        raise ValueError("Unexpected rescue study")
    if baseline.get("study") != "mixed-depth-recall-v1":
        raise ValueError("Unexpected baseline study")
    rows = report.get("rows", [])
    references = baseline.get("queries", [])
    if len(rows) != len(references) or len(rows) != 78:
        raise ValueError("Frozen corpus must contain exactly 78 aligned queries")
    if report.get("snapshot_sha256") != baseline.get("snapshot_sha256"):
        raise ValueError("Snapshot hashes disagree")

    changed: list[dict] = []
    media: set[int] = set()
    for index, (row, original) in enumerate(zip(rows, references, strict=True), 1):
        for name in ("query", "family", "lang", "target_id"):
            if row[name] != original[name]:
                raise ValueError(f"Query identity drift at {index}: {name}")
        base = row["modes"]["original"]["top50"]
        tail = row["modes"]["tail_10_30"]["top50"]
        if base != original["top50"] or len(base) != 50 or len(tail) != 50:
            raise ValueError(f"Original baseline drift at {index}")
        if len(set(base)) != 50 or len(set(tail)) != 50:
            raise ValueError(f"Repeated candidate at {index}")
        if tail[:10] != base[:10]:
            raise ValueError("Rescue altered original first page")
        if not row["routed"] and tail != base:
            raise ValueError("Unrouted query changed")
        if base[:CUTOFF] == tail[:CUTOFF]:
            continue
        if not row["routed"]:
            raise ValueError("Changed query was not routed")
        pool = sorted(set(base[:CUTOFF]) | set(tail[:CUTOFF]))
        changed.append({
            "key": f"Q-{index:03d}",
            "query": row["query"], "family_private": row["family"],
            "lang_private": row["lang"],
            "baseline_ids_private": base[:CUTOFF],
            "rescue_ids_private": tail[:CUTOFF],
            "pool_ids_private": pool,
        })
        media.update(pool)
    if not changed:
        raise ValueError("No changed first-30 search lists")
    return changed, media



def blank_review(query: dict, codes: dict[int, str], seed: int) -> dict:
    ids = list(query["pool_ids_private"])
    random.Random(seed).shuffle(ids)
    return {
        "query_code": query["key"], "query": query["query"],
        "items": [{
            "media_code": codes[mid], "image": f"images/{codes[mid]}.png",
            "grade": None,
        } for mid in ids],
    }


def create(root: Path, snapshot: Path, baseline_file: Path,
           rescue_file: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Review packet already exists; no overwrite")
    if not str(output).startswith(str(root / "data/diagnostics") + os.sep):
        raise ValueError("Private review must be under the project diagnostics")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    report = json.loads(rescue_file.read_text(encoding="utf-8"))
    if report.get("baseline_sha256") != hash_file(baseline_file):
        raise ValueError("Rescue A/B not tied to baseline report")
    if report.get("snapshot_sha256") != hash_file(snapshot):
        raise ValueError("Rescue A/B not tied to private SQLite snapshot")
    queries, ids = freeze_changed(report, baseline)
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        paths = {}
        for mid in sorted(ids):
            result = conn.execute(
                "SELECT local_path FROM media_items WHERE id=?", (mid,)
            ).fetchone()
            if not result or not result[0]:
                raise FileNotFoundError(f"Missing indexed media: {mid}")
            media = Path(result[0]).resolve()
            if not media.is_file() or not media.is_relative_to(root / "data/media"):
                raise ValueError(f"Media outside local project storage: {mid}")
            paths[mid] = media

    # Render to a private disposable stage. A failure never leaves a half-
    # complete review packet mistaken for valid human evaluation.
    import shutil
    import tempfile

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(
        prefix=f".{output.name}-building-", dir=output.parent
    ))
    os.chmod(stage, 0o700)
    try:
        images = stage / "images"
        images.mkdir(mode=0o700)
        rng = random.Random(SEED)
        codes = {
            mid: f"M-{index:03d}-{rng.getrandbits(32):08x}"
            for index, mid in enumerate(sorted(ids), 1)
        }
        media_records = {}
        for index, mid in enumerate(sorted(ids), 1):
            image = images / f"{codes[mid]}.png"
            frames = make_image(paths[mid], image)
            media_records[str(mid)] = {
                "blind_code": codes[mid],
                "source_path": str(paths[mid]),
                "source_sha256": hash_file(paths[mid]),
                "image_sha256": hash_file(image),
                "sampled_frames": frames,
            }
            if index % 40 == 0:
                print(f"blinded previews {index}/{len(ids)}", flush=True)
        mapping = {
            "stage": "PRIVATE_RANKINGS_AND_SOURCE_PATHS",
            "study": "text-rescue-human-top30-v1",
            "snapshot_sha256": hash_file(snapshot),
            "baseline_sha256": hash_file(baseline_file),
            "rescue_sha256": hash_file(rescue_file),
            "cutoff": CUTOFF,
            "original_query_count": len(report["rows"]),
            "changed_queries": queries, "media": media_records,
        }
        write_json(stage / "mapping_PRIVATE.json", mapping)
        for reviewer, offset in (("A", 41), ("B", 73)):
            order = queries.copy()
            random.Random(SEED + offset).shuffle(order)
            cards = [
                blank_review(query, codes, SEED + offset + i * 8191)
                for i, query in enumerate(order)
            ]
            data = {
                "stage": "INDEPENDENT_HUMAN_GRADES_EMPTY",
                "reviewer": reviewer, "cutoff": CUTOFF,
                "grading_scale": [0, 1, 2, 3], "queries": cards,
            }
            write_json(stage / f"reviewer_{reviewer}_EMPTY.json", data)
            markdown = [f"# StickerRadar — review {reviewer}", ""]
            for card in cards:
                markdown += [f"## {card['query_code']}", "", f"Query: {card['query']}", ""]
                for item in card["items"]:
                    markdown += [
                        f"### {item['media_code']}",
                        f"![{item['media_code']}]({item['image']})", "",
                    ]
            (stage / f"reviewer_{reviewer}_cards.md").write_text(
                "\n".join(markdown), encoding="utf-8"
            )
        # The local reviewer is a static file, with no network backend.
        (stage / "review.html").write_bytes(
            Path(__file__).with_name("offline_grading.html").read_bytes()
        )
        (stage / "README.md").write_text(
            "# Независимая разметка Qwen-text rescue, top-30\n\n"
            "Можно открыть review.html в локальном браузере, выбрать свой JSON,\n"
            "оценивать клавишами 0-3 и сохранять копию reviewer_*_filled.json.\n"
            "Формы также можно редактировать вручную. Данные не отправляются в сеть.\n\n"
            "Все формы ПОКА ПУСТЫЕ; модельные оценки не выдаются за человеческие.\n"
            "Рецензентам: открывайте только reviewer_A_cards.md или reviewer_B_cards.md\n"
            "и заполняйте копию своего reviewer_*_EMPTY.json. Рецензенты не должны\n"
            "сравнивать оценки до завершения обоих наборов. Изображения локальные,\n"
            "часть GIF/видео представлена тремя кадрами в одной картинке.\n"
            "Оцените каждый результат относительно англоязычного запроса:\n"
            "0 = не подходит, 1 = слабое совпадение, 2 = подходит, 3 = очень точно.\n"
            "Поставьте целочисленный grade для КАЖДОГО изображения, не меняйте код.\n"
            "Текст на изображении и саркастический смысл следует отличать от\n"
            "буквального ответа на запрос. Дубликат может быть релевантен,\n"
            "но одно визуальное сходство не гарантирует правильный смысл.\n\n"
            "mapping_PRIVATE.json содержит реальные ID, исходные пути и ранги.\n"
            "НИКОГДА не открывайте этот файл как аннотатор и не публикуйте его.\n"
            "Аннотатор НЕ видит прежнюю разметку assistant target_id, OCR, исходные\n"
            "ранги или принадлежность к варианту. Все 14 запросов ранее придуманы\n"
            "ассистентом, это не случайный пользовательский трафик.\n\n"
            "Оценка проводится на объединении top-30 обоих вариантов.\n"
            "Результат позволяет сравнить pooled nDCG@30 и Precision@30,\n"
            "но не является оценкой всех 5909 медиа или качества реального трафика.\n"
            "Пакет удаляем отдельно, оригинальные медиа и рабочую БД не меняем.\n",
            encoding="utf-8",
        )
        if output.exists():
            raise FileExistsError("Output appeared during rendering")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        "study": "text-rescue-human-top30-v1",
        "status": "READY_UNLABELED",
        "queries_changed": len(queries),
        "unique_media": len(ids),
        "total_grades_per_reviewer": sum(len(q["pool_ids_private"]) for q in queries),
        "dir": str(output),
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    os.chmod(path, 0o600)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("project-root", "snapshot", "baseline", "rescue", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    a = parser.parse_args()
    root = a.project_root.resolve()
    snapshot = a.snapshot.resolve()
    output = a.output.resolve()
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must explicitly point to the read-only SQLite snapshot")
    result = create(root, snapshot, a.baseline.resolve(),
                    a.rescue.resolve(), output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
