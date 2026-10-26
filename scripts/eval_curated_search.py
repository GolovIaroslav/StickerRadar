"""Evaluate semantic media search using manually labeled local GIF queries."""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_CORPUS = (
    Path(__file__).resolve().parents[1]
    / "research/diagnostics/gif_visual_corpus_v1.json"
)


def select_current_cases(
    cases: list[dict[str, Any]], conn: sqlite3.Connection,
    media_kind: str | None,
) -> list[dict[str, Any]]:
    """Avoid scoring historical GIFs that are no longer saved in Telegram."""
    if not cases:
        return []
    ids = [int(case["id"]) for case in cases]
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        "SELECT id,media_kind,is_saved_gif,is_installed,is_favorite,is_recent "
        f"FROM media_items WHERE id IN ({placeholders})",
        ids,
    ).fetchall()
    active = {
        int(row[0]) for row in rows
        if (media_kind is None or row[1] == media_kind)
        and (bool(row[2]) if row[1] == "gif" else bool(row[3] or row[4] or row[5]))
    }
    return [case for case in cases if int(case["id"]) in active]


def evaluate_cases(
    cases: list[dict[str, Any]],
    search_fn: Callable[..., list[Any]],
    *,
    media_kind: str | None = "gif",
    top_k: int = 20,
    active_only: bool = False,
) -> dict[str, Any]:
    if top_k < 1 or media_kind not in (None, "gif", "sticker"):
        raise ValueError("Invalid search mode or top_k")
    ids = [int(case["id"]) for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Corpus must have distinct media IDs")

    languages = {}
    for lang in ("ru", "en"):
        started = time.monotonic()
        ranks = []
        for case in cases:
            query = case[lang].strip()
            if not query:
                raise ValueError(f"Empty {lang} query for {case['id']}")
            search_kwargs = {}
            if media_kind is not None:
                search_kwargs["media_kind"] = media_kind
            if active_only:
                search_kwargs["active_only"] = True
            hits = search_fn(query, top_k, **search_kwargs)
            if media_kind is not None and any(hit.media_kind != media_kind for hit in hits):
                raise AssertionError("Kind-filtered search returned the wrong media")
            found = [hit.media_id for hit in hits]
            rank = found.index(case["id"]) + 1 if case["id"] in found else None
            ranks.append({"media_id": case["id"], "rank": rank})
        positions = [row["rank"] for row in ranks]
        languages[lang] = {
            "counts": {
                f"hit@{k}": sum(rank is not None and rank <= k for rank in positions)
                for k in (1, 5, 10, 20) if k <= top_k
            },
            "mrr": round(sum(1 / rank for rank in positions if rank) / len(positions), 4),
            "seconds": round(time.monotonic() - started, 2),
            "results": ranks,
        }
    return {"cases": len(cases), "media_kind": media_kind, "active_only": active_only,
            "top_k": top_k, "languages": languages}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--media-kind", choices=("all", "gif", "sticker"), default="gif")
    parser.add_argument(
        "--active-only", action="store_true",
        help="Evaluate only currently installed/saved Telegram media",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not args.corpus.is_file():
        parser.error(
            f"Evaluation corpus not found: {args.corpus}. "
            "Supply --corpus with a local labeled JSON file; "
            "private corpora are intentionally not bundled."
        )
    cases = json.loads(args.corpus.read_text(encoding="utf-8"))
    from app import db, search
    from app.embeddings import unload_shared_embedder
    from app.text_embed import unload_shared_text_embedder

    try:
        media_kind = None if args.media_kind == "all" else args.media_kind
        if args.active_only:
            cases = select_current_cases(cases, db.get_conn(), media_kind)
        report = evaluate_cases(
            cases, search.search, top_k=args.top_k,
            media_kind=media_kind, active_only=args.active_only,
        )
    finally:
        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
        print(f"Report saved to {args.output}")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
