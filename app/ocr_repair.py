"""Conservative PP-OCR rescue of empty captions without rebuilding image vectors.

Dry-run by default; operates on existing downloaded media. Re-embedding of
new OCR text is a separate explicit step to keep memory and disk bounded.
"""
from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from app import config, db
from app.ocr import normalize_text
from app.shadow_ocr import _image_path, _looks_plausible_text, _render_tgs_frame, run_ppocr_worker

_BATCH_SIZE = 20
_MIN_CONFIDENCE = 0.65


def _candidates(conn: sqlite3.Connection, limit: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT mi.id, mi.local_path, mi.ocr_text,
                  (SELECT mf.preview_path FROM media_frames mf
                   WHERE mf.media_id=mi.id ORDER BY mf.frame_index LIMIT 1) preview_path
           FROM media_items mi
           WHERE mi.download_status='ok' AND mi.ocr_status='ok'
             AND TRIM(COALESCE(mi.ocr_text, ''))=''
           ORDER BY mi.id LIMIT ?""",
        (limit,),
    ).fetchall()


def repair_empty_ocr(*, limit: int = 40, apply: bool = False) -> dict[str, int]:
    """Run bounded OCR batches; write only confidently recognized new captions."""
    if limit < 1:
        raise ValueError("--limit must be a positive integer")
    if apply:
        conn = db.get_conn()
    else:
        conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row

    stats = {"selected": 0, "processed": 0, "accepted": 0, "applied": 0,
             "skipped": 0, "errors": 0}
    try:
        candidates = _candidates(conn, limit)
        stats["selected"] = len(candidates)
        for start in range(0, len(candidates), _BATCH_SIZE):
            batch = candidates[start : start + _BATCH_SIZE]
            with tempfile.TemporaryDirectory(prefix="stickerradar-ocr-repair-") as tmp:
                paths: dict[Path, int] = {}
                for row in batch:
                    path = _image_path(row)
                    if path is None:
                        stats["skipped"] += 1
                        continue
                    if path.suffix.lower() == ".tgs":
                        try:
                            path = _render_tgs_frame(path, Path(tmp) / f"{row['id']}.png")
                        except Exception:
                            stats["skipped"] += 1
                            continue
                    paths[path.resolve()] = int(row["id"])

                results = run_ppocr_worker(list(paths)) if paths else []
                for result in results:
                    stats["processed"] += 1
                    if result.error:
                        stats["errors"] += 1
                        continue
                    confidence = sum(result.scores) / len(result.scores) if result.scores else 0.0
                    if confidence < _MIN_CONFIDENCE or not _looks_plausible_text(result.text):
                        continue
                    stats["accepted"] += 1
                    if apply:
                        db.mark_ocr_ok(
                            paths[result.path], normalize_text(result.text),
                            backend="ppocrv5-eslav", pipeline_version="ppocrv5-rescue-v1",
                        )
                        stats["applied"] += 1
    finally:
        if not apply:
            conn.close()

    action = "APPLY" if apply else "DRY RUN"
    print(f"PP-OCR rescue [{action}]: {stats}")
    if stats["accepted"] and not apply:
        print("No database changes. Run again with --apply to save confident matches.")
    if stats["applied"]:
        print("Refresh OCR-text vector indexes after this change:")
        print("  python -m app sync --ocr-text-embed")
        if config.TEXT_EMBED_ENABLED:
            print("  python -m app sync --text-embed-backfill")
    return stats
