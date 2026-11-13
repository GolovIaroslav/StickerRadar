"""Freeze an offline sticker-reply annotation queue from active media only.

No model run, no Telegram calls, no DB writes, no media copies.
Candidate tags are deliberately BLANK until independently reviewed.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

SEED = 20261113
CANDIDATE_QUOTAS = {
    "static:text": 110, "static:visual": 30,
    "video:text": 50, "video:visual": 20,
    "animated:text": 8, "animated:visual": 8,
    "gif:text": 8, "gif:visual": 6,
}
HOLDOUT_QUOTAS = {
    "static:text": 10, "static:visual": 5,
    "video:text": 5, "video:visual": 5,
    "animated:text": 1, "animated:visual": 1,
    "gif:text": 2, "gif:visual": 1,
}
# Human-positive and regression candidates anchor representation, NOT model training.
PINNED_IDS = (2605, 3144, 28242, 3011, 30720, 871, 4357, 681, 387, 2410, 1501)
STYLE_TERMS = {
    "dark": ("умер", "мертв", "смерт", "труп", "убий", "суиц", "покойник", "похорон"),
    "lewd": ("трах", "секс", "порн", "сиськ", "сись", "минет", "дроч",
             "оргаз", "похот", "трусы", "трусов", "трусик", "трусах",
             "пенис", "мастурб"),
    "profanity": ("пизд", "хуй", "нахуй", "еб", "бля", "сука", "долбо", "похуй"),
}
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def ocr_words(raw: str | None) -> list[str]:
    return WORD.findall(unicodedata.normalize("NFKC", raw or "").casefold())


def category(row: dict) -> str:
    media_type = "gif" if row["media_kind"] == "gif" else row["sticker_format"]
    words = ocr_words(row["ocr_text"])
    has_text = len(" ".join(words)) >= 4 and any(any(ch.isalpha() for ch in word) for word in words)
    return f"{media_type}:{'text' if has_text else 'visual'}"


def style_hints(raw: str | None) -> list[str]:
    content = unicodedata.normalize("NFKC", raw or "").casefold()
    return [label for label, terms in STYLE_TERMS.items() if any(term in content for term in terms)]


def pack(row: dict) -> str:
    if row["media_kind"] == "gif":
        return "saved-gif"
    return str(row["set_short_name"] or row["set_id"] or "ungrouped")


def distinct_text(raw: str | None) -> str:
    """Coarse duplicate guard for repeated animation OCR, not a caption rewrite."""
    words = ocr_words(raw)
    if not words:
        return ""
    # Repeated frame OCR has 2..10 copies of the same short phrase.
    if len(words) > 2:
        for length in range(1, min(16, len(words) // 2) + 1):
            if words[:length] == words[length:2 * length]:
                return " ".join(words[:length])
    return " ".join(words[:14])


def _choose(rows: list[dict], quotas: dict[str, int], *,
            seed: int, excludes: set[int], pins: tuple[int, ...] = ()) -> list[dict]:
    rng = random.Random(seed)
    pool = {group: [] for group in quotas}
    for item in sorted(rows, key=lambda r: r["id"]):
        group = category(item)
        if group in pool and item["id"] not in excludes and item["local_path"] and Path(item["local_path"]).is_file():
            pool[group].append(item)
    for values in pool.values():
        rng.shuffle(values)
    counts: collections.Counter[str] = collections.Counter()
    packs: collections.Counter[str] = collections.Counter()
    signatures: set[tuple[str, str]] = set()
    selected = []
    ids = {item["id"]: item for group in pool.values() for item in group}

    def accept(item: dict, *, pinned: bool = False) -> bool:
        group = category(item)
        p = pack(item)
        signature = (group, distinct_text(item["ocr_text"]))
        # Duplicate OCR captions often reflect duplicates of the same sticker text.
        if counts[group] >= quotas[group] or packs[p] >= (20 if p == "saved-gif" else 12):
            return False
        if group.endswith(":text") and signature in signatures and not pinned:
            return False
        selected.append(item)
        counts[group] += 1
        packs[p] += 1
        if group.endswith(":text"):
            signatures.add(signature)
        return True

    for mid in pins:
        if mid not in ids or not accept(ids[mid], pinned=True):
            raise ValueError(f"Missing/ineligible pinned candidate #{mid}")
        excludes.add(mid)

    for group, quota in quotas.items():
        current = pool[group]
        wanted = quota - counts[group]
        # The user prefers dark/lewd humor, but lexical hints are not validated tags.
        flagged = [r for r in current if {"dark", "lewd"} & set(style_hints(r["ocr_text"]))]
        unflagged = [r for r in current if not ({"dark", "lewd"} & set(style_hints(r["ocr_text"])))]
        target_flagged = min(len(flagged), round(wanted * 0.45)) if group.endswith(":text") else 0
        for rowslice, maximum in ((flagged, target_flagged), (unflagged, wanted), (flagged, wanted), (current, wanted)):
            got = 0
            for item in rowslice:
                if counts[group] >= quota or got >= maximum:
                    break
                if item["id"] in excludes:
                    continue
                if accept(item):
                    excludes.add(item["id"])
                    got += 1
        if counts[group] != quota:
            raise ValueError(f"Insufficient diverse media for {group}: {counts[group]}/{quota}")
    return selected


def read_active(db_path: Path) -> list[dict]:
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        rows = conn.execute("""
            SELECT id, media_kind, sticker_format, ocr_text, local_path, set_id, set_short_name
              FROM media_items
             WHERE (media_kind='gif' AND is_saved_gif=1)
                OR (media_kind!='gif' AND (is_installed=1 OR is_favorite=1 OR is_recent=1))
        """).fetchall()
    return [dict(row) for row in rows]


def build(rows: list[dict], old_sources: set[int], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    heldout = _choose(rows, HOLDOUT_QUOTAS, seed=seed + 1,
                      excludes=set(old_sources) | set(PINNED_IDS))
    blocked = {x["id"] for x in heldout}
    candidates = _choose(rows, CANDIDATE_QUOTAS, seed=seed,
                         excludes=blocked, pins=PINNED_IDS)
    assert not ({x["id"] for x in candidates} & {x["id"] for x in heldout})
    return candidates, heldout


def export_entry(row: dict) -> dict:
    raw = row["ocr_text"] or ""
    return {
        "media_id": row["id"], "kind": row["media_kind"],
        "format": row["sticker_format"], "group": category(row),
        "pack": pack(row), "original_path": row["local_path"],
        "ocr_raw": raw[:1200], "style_hints_unverified": style_hints(raw),
        "human_positive_or_regression_seed": row["id"] in PINNED_IDS,
        "tag_status": "pending", "description": None,
        "use_when": [], "avoid_when": [], "humor_mechanisms": [],
        "reply_intent": None, "human_reviewed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--old-baseline", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Destination exists: refusing to overwrite")
    old = json.loads(args.old_baseline.read_text())
    old_ids = {int(x["id"]) for x in old["sources"]}
    candidates, sources = build(read_active(args.db), old_ids)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "candidates.json").write_text(json.dumps({
        "version": 1, "seed": SEED, "annotation_state": "pending",
        "description": "Offline queue; no claimed model-generated use_when tags.",
        "entries": [export_entry(x) for x in candidates],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "frozen_holdout_sources.json").write_text(json.dumps({
        "version": 1, "seed": SEED + 1, "no_prior_research_source_overlap": True,
        "human_grades": None, "sources": [export_entry(x) for x in sources],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "catalog_count": len(candidates), "holdout_sources": len(sources),
        "by_group": dict(collections.Counter(category(x) for x in candidates)),
        "style_hints": dict(collections.Counter(h for x in candidates for h in style_hints(x["ocr_text"]))),
        "pinned": sum(x["id"] in PINNED_IDS for x in candidates),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
