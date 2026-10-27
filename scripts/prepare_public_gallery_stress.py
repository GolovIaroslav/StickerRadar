"""Pre-register an untouched StickerQueries gallery-size retrieval experiment.

Human English query strings and all gallery membership are frozen before
embedding. Unlike the original 48-image pilot, the target/gallery pool is new.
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
from pathlib import Path

SOURCE_SHA256 = "25f9b3927493cee3242223de9407b980931e64a2dc983dfdcb71f116602571ec"
REVISION = "c28a358226990ef183703bb3797c2b4c5b59e73c"
SEED = "20261027-unseen-gallery-v1"
FORMATS = ("png", "gif", "webm")
N_TARGET = 16
N_DISTRACTOR = 32


def _labels(raw: str) -> list[str]:
    labels = []
    seen = set()
    for piece in raw.split(","):
        text = " ".join(piece.split())
        key = text.casefold()
        if text and len(text) <= 200 and key not in seen:
            labels.append(text)
            seen.add(key)
    return labels


def freeze(csv_bytes: bytes, excluded: set[str]) -> dict:
    if hashlib.sha256(csv_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError("Public dataset CSV checksum changed")
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    if len(rows) != 1115 or set(rows[0]) != {"sticker_id", "labeled_queries"}:
        raise ValueError("Unexpected CSV format or count")
    if len(excluded) != 48:
        raise ValueError("Expected the previous 48 public pilot stickers as exclusions")
    eligible: dict[str, list[tuple[str, list[str]]]] = {ext: [] for ext in FORMATS}
    ids = set()
    for item in rows:
        name = item["sticker_id"]
        match = re.fullmatch(r"[0-9]{10,22}\.(png|gif|webm)", name)
        if match is None or name in ids:
            raise ValueError("Unsafe or duplicate upstream filename")
        ids.add(name)
        if name not in excluded:
            eligible[match.group(1)].append((name, _labels(item["labeled_queries"])))
    if not excluded.issubset(ids):
        raise ValueError("Previously used public samples not found in source")

    targets = []
    distractors = []
    for fmt in FORMATS:
        available = sorted(eligible[fmt])
        eligible_targets = [(name, labels) for name, labels in available if len(labels) >= 2]
        if len(eligible_targets) < N_TARGET or len(available) < N_TARGET + N_DISTRACTOR:
            raise ValueError("Insufficient new public candidates")
        target_names = {name for name, _ in random.Random(
            f"{SEED}:{fmt}:target").sample(eligible_targets, N_TARGET)}
        for name, labels in available:
            if name in target_names:
                questions = random.Random(f"{SEED}:{name}:questions").sample(labels, 2)
                targets.append({"sticker_id": name, "format": fmt, "queries": questions})
        remaining = [(name, labels) for name, labels in available if name not in target_names]
        chosen = random.Random(f"{SEED}:{fmt}:distractor").sample(remaining, N_DISTRACTOR)
        distractors.extend({"sticker_id": name, "format": fmt} for name, _ in chosen)

    # Add 16 per format, then the remaining 16 per format.
    mid = [row for fmt in FORMATS
           for row in [v for v in distractors if v["format"] == fmt][:16]]
    extra = [row for fmt in FORMATS
             for row in [v for v in distractors if v["format"] == fmt][16:]]
    ordered = mid + extra
    target_ids = {row["sticker_id"] for row in targets}
    distractor_ids = {row["sticker_id"] for row in ordered}
    if len(targets) != 48 or len(ordered) != 96 or target_ids & distractor_ids:
        raise ValueError("Unbalanced public retrieval gallery")
    return {
        "study": "public-stickerqueries-unseen-gallery-growth-v1",
        "source": "metchee/sticker-queries",
        "revision": REVISION,
        "source_sha256": SOURCE_SHA256,
        "seed": SEED,
        "excluded_previous_pilot": sorted(excluded),
        "targets": targets,
        "distractors": ordered,
        "queries": 96,
        "gallery_sizes": (48, 96, 144),
        "limitations": [
            "English human source queries, one known positive only",
            "Balanced media formats, not random Telegram traffic",
            "Candidate count 144 is far below real catalog size of 5909",
            "All target/distractor identities frozen prior to inference",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--prior-sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, old, output = (args.csv.resolve(), args.prior_sample.resolve(),
                           args.output.resolve())
    if not source.is_file() or not old.is_file() or output.exists():
        parser.error("Existing pinned inputs and a new output file are required")
    prev = json.loads(old.read_text(encoding="utf-8"))
    if prev.get("study") != "public-stickerqueries-human-english-target-retrieval-v1":
        parser.error("Unknown previous public pilot manifest")
    data = freeze(source.read_bytes(), {x["sticker_id"] for x in prev["items"]})
    if output.parent.name != "20261027-public-gallery-stress-v1":
        parser.error("Expected dedicated diagnostics output directory")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.chmod(output, 0o600)
    print(json.dumps({"targets": len(data["targets"]), "distractors": len(data["distractors"]),
                      "queries": data["queries"], "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
