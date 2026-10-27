"""Reproducible warm-search timing with light, separate stage measurements.

Read-only on a frozen local SQLite snapshot. Scores and full top50 must match
the pre-existing baseline; does not change model state or reindex private media.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts.eval_vlm_caption_shadow import hash_file

SEED = 20261027
STAGES = {
    "image_embedding": ("Embedder", "embed_text"),
    "text_embedding": ("TextEmbedder", "embed_text"),
    "cache_load": ("search", "_load"),
    "metadata_fts": ("search", "_fts_ranked_ids"),
    "ocr_fts": ("search", "_ocr_fts_ranked_ids"),
    "ocr_fuzzy": ("search", "ocr_text_match_score"),
    "phrase_bonus": ("search", "_ocr_phrase_bonus"),
    "rrf_fusion": ("search", "_rrf_fuse_weighted"),
}


def sample_cases(rows: list[dict], *, per_stratum: int) -> list[dict]:
    if per_stratum < 1:
        raise ValueError("Sample size must be positive")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["lang"])].append(row)
    expected = {(kind, language) for kind in ("text", "gif", "visual")
                for language in ("ru", "en")}
    if set(groups) != expected or any(len(groups[key]) < per_stratum for key in expected):
        raise ValueError("Frozen manifest must contain six sufficiently populated strata")
    selection = [
        item for key in sorted(expected)
        for item in groups[key][:per_stratum]
    ]
    random.Random(SEED).shuffle(selection)
    return selection


def profile_one(search_fn, query: str, *, stage_map: dict):
    times: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    with ExitStack() as stack:
        for stage, (owner, method) in stage_map.items():
            original = getattr(owner, method)

            def measured(*args, _original=original, _stage=stage, **kwargs):
                begin = time.perf_counter()
                try:
                    return _original(*args, **kwargs)
                finally:
                    times[_stage] += time.perf_counter() - begin
                    counts[_stage] += 1

            stack.enter_context(patch.object(owner, method, measured))
        begin = time.perf_counter()
        ids = [item.media_id for item in search_fn(
            query, top_k=50, media_kind=None, active_only=True
        )]
        elapsed = time.perf_counter() - begin
    return ids, elapsed, dict(times), dict(counts)


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("No latency measurements")
    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * fraction
    left = int(position)
    weight = position - left
    return sorted_values[left] * (1 - weight) + sorted_values[min(left + 1, len(values) - 1)] * weight


def run(cases: list[dict], search_fn, stage_map: dict) -> dict:
    sample = []
    # Loading the models/index is not part of warm-query latency.
    search_fn(cases[0]["query"], top_k=50, media_kind=None, active_only=True)
    for idx, row in enumerate(cases, 1):
        start = time.perf_counter()
        original = [x.media_id for x in search_fn(
            row["query"], top_k=50, media_kind=None, active_only=True
        )]
        bare = time.perf_counter() - start
        measured, instrumented, durations, calls = profile_one(
            search_fn, row["query"], stage_map=stage_map
        )
        if original != row["top50"] or measured != row["top50"]:
            raise ValueError(f"Search rank drift on frozen case {idx}")
        stages = {stage: round(durations.get(stage, 0) * 1000, 3)
                  for stage in stage_map}
        accounted = sum(durations.values())
        sample.append({
            "case": f"{row['family']}/{row['lang']}/{idx}",
            "bare_ms": round(bare * 1000, 3),
            "instrumented_ms": round(instrumented * 1000, 3),
            "stages_ms": stages,
            "stage_calls": {stage: calls.get(stage, 0) for stage in stage_map},
            "other_ms": round(max(0.0, instrumented - accounted) * 1000, 3),
            "top50_equal_baseline": True,
        })
        print(f"warm {idx}/{len(cases)} {row['family']}/{row['lang']} "
              f"bare_ms={bare * 1000:.1f} ocr_fuzzy_ms={stages.get('ocr_fuzzy', 0):.1f}",
              flush=True)
    return {
        "queries": sample,
        "summary": {
            "bare_p50_ms": round(statistics.median(x["bare_ms"] for x in sample), 3),
            "bare_p95_ms": round(percentile([x["bare_ms"] for x in sample], .95), 3),
            "stage_median_ms": {
                stage: round(statistics.median(row["stages_ms"][stage] for row in sample), 3)
                for stage in stage_map
            },
            "stage_median_calls": {
                stage: statistics.median(row["stage_calls"][stage] for row in sample)
                for stage in stage_map
            },
            "full_top50_rank_drifts": 0,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-stratum", type=int, default=2)
    args = parser.parse_args()
    baseline, snapshot, output = args.baseline.resolve(), args.snapshot.resolve(), args.output.resolve()
    if not baseline.is_file() or not snapshot.is_file() or output.exists():
        parser.error("Existing frozen inputs and fresh output path required")
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        parser.error("DB_PATH must be the frozen study snapshot")
    frozen = json.loads(baseline.read_text(encoding="utf-8"))
    if frozen["snapshot_sha256"] != hash_file(snapshot):
        parser.error("Snapshot hash disagrees with pre-existing result")
    selected = sample_cases(frozen["queries"], per_stratum=args.per_stratum)

    from app import config, db, search
    from app.embeddings import Embedder, unload_shared_embedder
    from app.text_embed import TextEmbedder, unload_shared_text_embedder
    if config.DB_PATH.resolve() != snapshot or not config.TEXT_EMBED_ENABLED:
        parser.error("Incorrect local embedding configuration")
    owners = {"Embedder": Embedder, "TextEmbedder": TextEmbedder, "search": search}
    stage_map = {name: (owners[owner], method)
                 for name, (owner, method) in STAGES.items()}
    started = time.perf_counter()
    try:
        measurements = run(selected, search.search, stage_map)
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    if hash_file(snapshot) != frozen["snapshot_sha256"]:
        raise ValueError("Frozen snapshot changed during latency study")
    report = {
        "study": "warm-local-search-stage-latency-v1",
        "snapshot_sha256": frozen["snapshot_sha256"],
        "baseline_sha256": hash_file(baseline),
        "search_source_sha256": hash_file(Path(search.__file__)),
        "selection_seed": SEED, "per_stratum": args.per_stratum,
        "scope": "media_kind=None active_only=True top50; identical frozen full lists",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "measurement": measurements,
        "limitations": [
            "Sample is a tiny stratified subset of assistant-authored queries",
            "Instrumented timings include wrapper overhead; uninstrumented timings separate",
            "Stage durations are exclusive only where wrappers do not nest",
            "Warm-query times do not include model/index cold startup",
            "Operating-system load and thermal conditions can alter timing",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print("RESULT", json.dumps(report["measurement"]["summary"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
