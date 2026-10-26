"""Safely migrate old GLM OCR to local PP-OCR without clearing image vectors.

The previous caption is saved as shadow OCR before promotion. Non-promotable
PP-OCR results remain available as shadow observations, without replacing the
old caption. This worker never downloads models or Telegram files.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
from pathlib import Path

from app import config, db, preview
from app.ocr import current_provenance, normalize_text
from app.shadow_ocr import _looks_plausible_text, run_ppocr_worker

_OBSERVATION = "ppocrv5-eslav-migration-v1"
_OLD_CAPTION = "legacy-glm-ocr-backup-v1"


def _candidates(conn: sqlite3.Connection, limit: int) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT mi.* FROM media_items mi
        WHERE mi.download_status='ok' AND mi.preview_status='ok'
          AND mi.ocr_status='ok' AND mi.ocr_backend='glm-ocr'
          AND NOT EXISTS (
            SELECT 1 FROM ocr_shadow obs
            WHERE obs.media_id=mi.id AND obs.backend=?
          )
        ORDER BY mi.id LIMIT ?
        """, (_OBSERVATION, limit),
    ).fetchall()


def _promote(old: str, new: str, scores: list[float]) -> bool:
    if not new.strip():
        return not bool(old.strip())
    if not _looks_plausible_text(new):
        return False
    return bool(scores) and (sum(scores) / len(scores)) >= 0.65


def _remaining(conn: sqlite3.Connection) -> int:
    return conn.execute(
        """
        SELECT COUNT(*) FROM media_items mi
        WHERE mi.download_status='ok' AND mi.preview_status='ok'
          AND mi.ocr_status='ok' AND mi.ocr_backend='glm-ocr'
          AND NOT EXISTS (
            SELECT 1 FROM ocr_shadow obs
            WHERE obs.media_id=mi.id AND obs.backend=?
          )
        """, (_OBSERVATION,),
    ).fetchone()[0]


def _verify_refreshed_text(conn: sqlite3.Connection, rows: list[sqlite3.Row],
                           model_ids: list[str]) -> None:
    """Fail loudly if an embedding backfill silently skipped an updated caption."""
    for row in rows:
        media_id = int(row["id"])
        current = conn.execute(
            "SELECT ocr_backend,ocr_text FROM media_items WHERE id=?", (media_id,),
        ).fetchone()
        text = (current["ocr_text"] or "").strip()
        if current["ocr_backend"] != "ppocrv5-eslav" or not text:
            continue
        for model in model_ids:
            vector = conn.execute(
                "SELECT source_text FROM media_text_embeddings "
                "WHERE media_id=? AND model_name=?",
                (media_id, model),
            ).fetchone()
            if vector is None or vector["source_text"] != text:
                raise RuntimeError(
                    f"Missing or stale {model} OCR text vector for media {media_id}"
                )


def _process_batch(conn: sqlite3.Connection, rows: list[sqlite3.Row],
                   ffmpeg: str) -> dict[str, int]:
    """Read PP-OCR results before promoting any canonical caption."""
    pending = []
    paths: list[Path] = []
    touched: list[int] = []
    promoted = retained = 0
    backend, model_ref, version = current_provenance("ppocrv5-eslav")
    try:
        for row in rows:
            media_id = int(row["id"])
            touched.append(media_id)
            frames = db.list_frames_for_media(media_id)
            if not frames or not all(Path(f["preview_path"]).is_file() for f in frames):
                preview.extract_previews(row, ffmpeg)
                status = conn.execute(
                    "SELECT preview_status FROM media_items WHERE id=?", (media_id,)
                ).fetchone()[0]
                if status != "ok":
                    # Preserve the previously healthy index on a failed
                    # regeneration. Existing image vectors remain untouched.
                    conn.execute(
                        "UPDATE media_items SET preview_status='ok' WHERE id=?", (media_id,)
                    )
                    conn.commit()
                    db.upsert_ocr_shadow(
                        media_id=media_id, backend=_OBSERVATION, text="",
                        boxes_json=json.dumps({"error": "preview regeneration failed"}),
                        scores_json="[]",
                    )
                    print(f"  Could not re-render media {media_id}; retaining old OCR.", flush=True)
                    retained += 1
                    continue
                frames = db.list_frames_for_media(media_id)
            pairs = [(f, Path(f["preview_path"])) for f in frames]
            if not pairs or not all(path.is_file() for _, path in pairs):
                db.upsert_ocr_shadow(
                    media_id=media_id, backend=_OBSERVATION, text="",
                    boxes_json=json.dumps({"error": "preview frames missing"}),
                    scores_json="[]",
                )
                print(f"  No readable frames for media {media_id}; retaining old OCR.", flush=True)
                retained += 1
                continue
            pending.append((row, pairs))
            paths.extend(path for _frame, path in pairs)

        results = run_ppocr_worker(paths)
        if len(results) != len(paths):
            raise RuntimeError("PP-OCR returned an incomplete frame batch")
        offset = 0
        for row, pairs in pending:
            media_id = int(row["id"])
            current = results[offset:offset + len(pairs)]
            offset += len(pairs)
            if any(result.error for result in current):
                detail = next(result.error for result in current if result.error)
                db.upsert_ocr_shadow(
                    media_id=media_id, backend=_OBSERVATION, text="",
                    boxes_json=json.dumps({"error": str(detail)[:250]}),
                    scores_json="[]",
                )
                print(f"  PP-OCR error on media {media_id}; old caption retained: {detail}", flush=True)
                retained += 1
                continue
            raw = " ".join(result.text for result in current if result.text.strip())
            norm_parts = [normalize_text(result.text) for result in current]
            normalized = " ".join(part for part in norm_parts if part).strip()
            scores = [value for result in current for value in result.scores]
            old = (row["ocr_text"] or "").strip()
            if not _promote(old, normalized, scores):
                db.upsert_ocr_shadow(
                    media_id=media_id, backend=_OBSERVATION,
                    text=raw,
                    boxes_json=json.dumps([result.boxes for result in current], ensure_ascii=False),
                    scores_json=json.dumps(scores),
                )
                retained += 1
                continue
            if old and old != normalized:
                db.upsert_ocr_shadow(
                    media_id=media_id, backend=_OLD_CAPTION, text=old,
                    boxes_json="[]", scores_json="[]",
                )
            for (frame, _path), result in zip(pairs, current, strict=True):
                db.upsert_frame_ocr(
                    frame["id"], result.text, normalize_text(result.text),
                    sum(result.scores) / len(result.scores) if result.scores else 0.0,
                    backend=backend, model_ref=model_ref, pipeline_version=version,
                )
            db.mark_ocr_ok(
                media_id, normalized, backend=backend,
                model_ref=model_ref, pipeline_version=version,
            )
            # Completion marker last: on any earlier crash the media is still
            # eligible for retry (or already has canonical PP-OCR provenance).
            db.upsert_ocr_shadow(
                media_id=media_id, backend=_OBSERVATION,
                text=raw,
                boxes_json=json.dumps([result.boxes for result in current], ensure_ascii=False),
                scores_json=json.dumps(scores),
            )
            promoted += 1
        return {"selected": len(rows), "promoted": promoted, "retained": retained}
    finally:
        for media_id in touched:
            preview.delete_previews(media_id)


def run(*, batch_size: int = 25, max_batches: int = 0, apply: bool = False,
        min_free_gib: int = 5) -> int:
    if not 1 <= batch_size <= 60 or max_batches < 0 or min_free_gib < 1:
        raise ValueError("Invalid batch, batch limit, or free disk threshold")
    config.ensure_dirs()
    conn = db.get_conn()
    total = _remaining(conn)
    print(f"Legacy GLM-OCR candidates: {total}", flush=True)
    if not apply:
        print("Dry-run only; pass --apply to migrate OCR and refresh text vectors.", flush=True)
        db.close()
        return 0

    fd = os.open(config.DATA_DIR / "model-backfill.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another indexing process is active") from exc

        from app.scanner import _run_ocr_text_embed, _run_text_embed_backfill
        from app.text_embed import get_shared_text_embedder

        ffmpeg = config.require_ffmpeg()
        expected_models = [config.MODEL_NAME]
        if config.TEXT_EMBED_ENABLED:
            expected_models.append(get_shared_text_embedder().model_id())
        completed = 0
        while _remaining(conn):
            if max_batches and completed >= max_batches:
                break
            if shutil.disk_usage(config.DATA_DIR).free < min_free_gib * 1024 ** 3:
                raise RuntimeError("Not enough free disk space for safe OCR migration")
            rows = _candidates(conn, batch_size)
            if not rows:
                break
            stats = _process_batch(conn, rows, ffmpeg)
            # Text changed -> mark_ocr_ok invalidated both old semantic vectors.
            if stats["promoted"]:
                _run_text_embed_backfill(None)
                _run_ocr_text_embed(None)
                _verify_refreshed_text(conn, rows, expected_models)
            completed += 1
            print(
                f"OCR migration batch {completed}: {stats}, "
                f"remaining={_remaining(conn)}", flush=True,
            )
        # Also restore text vectors left missing by an interrupted prior run.
        _run_text_embed_backfill(None)
        _run_ocr_text_embed(None)
        print(f"OCR migration stopped: remaining={_remaining(conn)}", flush=True)
        return 0
    finally:
        from app.embeddings import unload_shared_embedder
        from app.text_embed import unload_shared_text_embedder

        unload_shared_text_embedder()
        unload_shared_embedder()
        db.close()
        os.close(fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--min-free-gib", type=int, default=5)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    return run(
        batch_size=args.batch_size, max_batches=args.max_batches,
        apply=args.apply, min_free_gib=args.min_free_gib,
    )


if __name__ == "__main__":
    raise SystemExit(main())
