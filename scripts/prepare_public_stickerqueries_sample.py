"""Freeze a small human-annotated public EN sticker retrieval sample, before models.

Data: https://huggingface.co/datasets/metchee/sticker-queries (MIT).
The exact source CSV must be downloaded at the pinned dataset revision.
Queries are human-authored but they identify just one original sticker;
do not misinterpret target hit as exhaustive precision/nDCG.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

REVISION = "c28a358226990ef183703bb3797c2b4c5b59e73c"
SEED = 20261027
CSV_NAME = "sticker_queries_en_release.csv"
ALLOWED = ("png", "gif", "webm")


def select(raw: bytes, *, count_per_format: int = 16) -> dict:
    if count_per_format < 1:
        raise ValueError("Invalid per-format sample size")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if len(rows) != 1115 or (rows and set(rows[0]) != {"sticker_id", "labeled_queries"}):
        raise ValueError("Source English CSV version changed")
    pool = {ext: [] for ext in ALLOWED}
    ids_seen = set()
    exclusions = Counter()
    for row in rows:
        name = row["sticker_id"]
        match = re.fullmatch(r"[0-9]{10,22}\.(png|gif|webm)", name)
        if not match or name in ids_seen:
            raise ValueError("Unsafe or duplicated sticker file path")
        ids_seen.add(name)
        labels = []
        seen = set()
        for phrase in row["labeled_queries"].split(","):
            phrase = " ".join(phrase.split())
            if not phrase or len(phrase) > 200 or phrase.casefold() in seen:
                continue
            labels.append(phrase)
            seen.add(phrase.casefold())
        if len(labels) < 2:
            exclusions[match.group(1)] += 1
            continue
        pool[match.group(1)].append((name, labels))

    selection = []
    for ext in ALLOWED:
        candidates = sorted(pool[ext])
        if len(candidates) < count_per_format:
            raise ValueError(f"Not enough doubly annotated {ext} files")
        sampled = random.Random(f"{SEED}:{ext}").sample(candidates, count_per_format)
        for name, labels in sorted(sampled):
            queries = random.Random(f"{SEED}:{name}").sample(labels, 2)
            selection.append({"sticker_id": name, "format": ext, "queries": queries})
    return {
        "study": "public-stickerqueries-human-english-target-retrieval-v1",
        "source": "metchee/sticker-queries",
        "source_revision": REVISION,
        "source_csv": CSV_NAME,
        "source_csv_sha256": hashlib.sha256(raw).hexdigest(),
        "license": "MIT",
        "selection_seed": SEED,
        "total_csv_rows": len(rows),
        "count_per_format": count_per_format,
        "excluded_fewer_than_two_unique_queries_by_format": dict(exclusions),
        "selected_stickers": len(selection),
        "selected_queries": 2 * len(selection),
        "items": selection,
        "limitations": [
            "Only public English queries; not Russian-language relevance evidence",
            "One original sticker is a known positive, not the only relevant result",
            "Comma-separated labels from original CSV are treated as separate queries",
            "Only entries with at least two distinct queries can enter this sample",
            "Sample is intentionally balanced by PNG/GIF/WebM; not representative traffic",
            "Queries and selected IDs fixed before any model inference",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    csv_path, output = a.csv.resolve(), a.output.resolve()
    if not csv_path.is_file() or output.exists():
        p.error("Pinned CSV must exist, output must be new")
    data = select(csv_path.read_bytes())
    if output.parent != csv_path.parent:
        p.error("Freeze output must be next to source CSV")
    with output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.chmod(output, 0o600)
    print(json.dumps({
        "images": data["selected_stickers"],
        "queries": data["selected_queries"],
        "source_sha256": data["source_csv_sha256"],
        "output": str(output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
