"""Prepare a *blank* two-reviewer local media packet, without OCR/AI labels.

The private selection key is separated from annotator-facing cards. Source
media and snapshot are read-only; only new files under data/diagnostics are made.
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
STRATA = {"static_ocr": 8, "static_blank": 8, "video": 6, "tgs": 2, "gif": 8}
PRIOR_FILES = (
    "research/diagnostics/text_sticker_corpus_v1.json",
    "research/diagnostics/gif_visual_corpus_saved_v2.json",
    "research/diagnostics/gif_visual_corpus_v1.json",
    "data/diagnostics/20261025-validation-selection.json",
    "data/diagnostics/20261026-ocr-visual-reference-benchmark/visual-reference-assistant.json",
    "data/diagnostics/20261026-caption-rerank-v1/manifest.json",
)


def prior_targets(root: Path) -> tuple[set[int], dict[str, str]]:
    excluded: set[int] = set()
    hashes = {}
    for relative in PRIOR_FILES:
        file = root / relative
        if not file.is_file():
            raise FileNotFoundError(relative)
        data = json.loads(file.read_text(encoding="utf-8"))
        if relative.endswith("/manifest.json"):
            ids = set(map(int, data["candidates"])) | {
                int(q["target_id"]) for q in data["queries"]
            }
        elif isinstance(data, list):
            ids = {int(x["id"]) for x in data}
        else:
            ids = {int(x["id"]) for x in data["items"]}
        excluded.update(ids)
        hashes[relative] = hash_file(file)
    return excluded, hashes


def category(row: sqlite3.Row) -> str | None:
    if row["media_kind"] == "gif":
        return "gif" if row["is_saved_gif"] else None
    if row["media_kind"] != "sticker":
        return None
    if not (row["is_installed"] or row["is_favorite"] or row["is_recent"]):
        return None
    fmt = row["sticker_format"]
    if fmt == "video":
        return "video"
    if fmt == "animated":
        return "tgs"
    if fmt == "static":
        if row["ocr_backend"] == "manual-reviewed":
            return None
        return "static_ocr" if (row["ocr_text"] or "").strip() else "static_blank"
    return None


def select_rows(rows: list[sqlite3.Row], excluded: set[int]) -> list[dict]:
    pools = {kind: [] for kind in STRATA}
    for row in rows:
        if row["id"] in excluded or not row["local_path"]:
            continue
        path = Path(row["local_path"])
        if not path.is_file():
            continue
        kind = category(row)
        if kind:
            pools[kind].append(row)
    rng = random.Random(SEED)
    selected = []
    for kind, count in STRATA.items():
        options = sorted(pools[kind], key=lambda row: row["id"])
        if len(options) < count:
            raise ValueError(f"Not enough images for {kind}: {len(options)}")
        for row in rng.sample(options, count):
            source = Path(row["local_path"]).resolve()
            selected.append({
                "id": int(row["id"]), "private_category": kind,
                "source_path": str(source), "source_sha256": hash_file(source),
            })
    if len({x["id"] for x in selected}) != sum(STRATA.values()):
        raise ValueError("Duplicate samples")
    rng.shuffle(selected)
    for index, row in enumerate(selected):
        row["blind_code"] = f"M-{index+1:03d}-{rng.getrandbits(32):08x}"
    return selected


def blank_card(row: dict) -> dict:
    code = row["blind_code"]
    return {
        "code": code, "image": f"images/{code}.png",
        "text_present": None, "visible_text_exact": "",
        "secondary_text_exact": "", "visual_description": "",
        "emotion": "", "conversational_intent": "",
        "query_ru": "", "query_en": "", "readability": None, "notes": "",
    }


def run(root: Path, db: Path, outdir: Path) -> dict:
    if outdir.exists():
        raise FileExistsError("Review directory already exists")
    excluded, hashes = prior_targets(root)
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Snapshot integrity check failed")
        rows = conn.execute(
            "SELECT id,media_kind,sticker_format,is_installed,is_favorite,"
            "is_recent,is_saved_gif,ocr_text,ocr_backend,local_path FROM media_items"
        ).fetchall()
    chosen = select_rows(rows, excluded)
    outdir.mkdir(mode=0o700, parents=True)
    images = outdir / "images"
    images.mkdir(mode=0o700)
    for row in chosen:
        dest = images / f'{row["blind_code"]}.png'
        row["frames_extracted"] = make_image(Path(row["source_path"]), dest)
        row["image_sha256"] = hash_file(dest)
    private = {
        "stage": "PRIVATE_MAPPING_NOT_FOR_REVIEWER",
        "selection_seed": SEED, "strata": STRATA,
        "previous_evaluation_hashes": hashes, "excluded_count": len(excluded),
        "snapshot_sha256": hash_file(db), "rows": chosen,
    }
    (outdir / "selection_PRIVATE.json").write_text(
        json.dumps(private, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for reviewer, seed in (("A", SEED + 1), ("B", SEED + 2)):
        order = chosen.copy()
        random.Random(seed).shuffle(order)
        data = {
            "stage": "HUMAN_LABELS_EMPTY", "reviewer": reviewer,
            "entries": [blank_card(row) for row in order],
        }
        (outdir / f"reviewer_{reviewer}_EMPTY.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    cards = [
        "# StickerRadar: изображения для слепой разметки", "",
        "В этом пакете нет человеческих ответов. Не смотрите selection_PRIVATE.json.",
        "",
    ]
    for row in chosen:
        code = row["blind_code"]
        cards.extend([f"### {code}", f"![{code}](images/{code}.png)", ""])
    (outdir / "review_cards.md").write_text("\n".join(cards), encoding="utf-8")
    guide = """# Независимая человеческая разметка

Всё пока НЕРАЗМЕЧЕНО. Не переносите метки моделей, OCR и прошлых ассистентов.
Каждый аннотатор заполняет отдельную КОПИЮ reviewer_A_EMPTY.json или
reviewer_B_EMPTY.json, не сверяясь со вторым аннотатором.

Откройте review_cards.md и изображения в images. Не открывайте
selection_PRIVATE.json до завершения независимых оценок.
text_present: true / false / null (неясно). visible_text_exact: буквально
видимая основная надпись, со всеми ошибками, знаками и языками.
secondary_text_exact: отдельно водяные знаки и вторичные надписи.
visual_description: видимые объекты, действие, цвет, жесты и второстепенные
объекты. emotion / conversational_intent: предполагаемая реакция.
Если смысл неизвестен, так и укажите; не выдумывайте смысл или надписи.
query_ru и query_en: естественные поисковые запросы собственными словами.
readability: 0-3 (0 - нечитаемо), при сомнении оставляйте null.

После завершения двух независимых форм необходимо создать отдельный
перемешанный список результатов поиска и оценить каждый результат по шкале
0-3 для вычисления precision и graded nDCG. Сейчас это НЕ сделано.

Приватные изображения оставляются на этом локальном компьютере, не
отправляются в сторонние API. Боевой индекс не меняется.
"""
    (outdir / "README.md").write_text(guide, encoding="utf-8")
    return {
        "status": "READY_NOT_HUMAN_LABELED",
        "samples": len(chosen), "strata": STRATA,
        "excluded_previous": len(excluded), "dir": str(outdir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("project-root", "db-snapshot", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    db = args.db_snapshot.resolve()
    output = args.output_dir.resolve()
    if not str(output).startswith(str(root / "data/diagnostics") + os.sep):
        parser.error("Outputs must stay in project data/diagnostics")
    if Path(os.environ.get("DB_PATH", "")).resolve() != db:
        parser.error("DB_PATH must point to the read-only SQLite snapshot")
    print(json.dumps(run(root, db, output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
