"""Resume local visual indexing in small batches without replacing old vectors.

Run from the project root:
    python -m scripts.backfill_embeddings --batch-size 40

One-time worker, no Telegram API calls or model downloads. Suitable for a
resource-limited systemd user service. Stop it with SIGTERM at any point.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
from pathlib import Path

from app import config, db, scanner
from app.embeddings import unload_shared_embedder

_MIN_FREE_GIB = 4


def _remaining(model_name: str) -> int:
    return db.get_conn().execute(
        """
        SELECT COUNT(*) FROM media_items mi
        WHERE mi.download_status='ok'
          AND mi.preview_status != 'failed'
          AND (
            NOT EXISTS (SELECT 1 FROM media_frames mf WHERE mf.media_id=mi.id)
            OR EXISTS (
              SELECT 1 FROM media_frames mf
              WHERE mf.media_id=mi.id
                AND NOT EXISTS (
                  SELECT 1 FROM frame_embeddings fe
                  WHERE fe.frame_id=mf.id AND fe.model_name=?
                )
            )
            OR (
              mi.ocr_status='ok' AND TRIM(COALESCE(mi.ocr_text,''))!=''
              AND NOT EXISTS (
                SELECT 1 FROM media_text_embeddings mte
                WHERE mte.media_id=mi.id AND mte.model_name=?
                  AND mte.source_text=TRIM(mi.ocr_text)
              )
            )
          )
        """,
        (model_name, model_name),
    ).fetchone()[0]


def run(*, batch_size: int = 40, max_batches: int = 0,
        min_free_gib: int = _MIN_FREE_GIB) -> int:
    if not 1 <= batch_size <= 100:
        raise ValueError("batch size must be 1–100")
    if max_batches < 0 or min_free_gib < 1:
        raise ValueError("max batches must be >=0 and free disk threshold >=1 GiB")
    if config.MODEL_NAME != "google/embeddinggemma-2-gguf":
        raise RuntimeError("This backfill worker requires the local EmbeddingGemma 2 backend")

    config.ensure_dirs()
    lockfile = Path(config.DATA_DIR) / "model-backfill.lock"
    fd = os.open(lockfile, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another visual backfill is already running") from exc

        previous = _remaining(config.MODEL_NAME)
        print(f"EmbeddingGemma 2: {previous} media items lack complete vectors", flush=True)
        round_number = 0
        while previous:
            if max_batches and round_number >= max_batches:
                print(f"Stopped at requested batch limit, {previous} remaining", flush=True)
                return 0
            free = shutil.disk_usage(config.DATA_DIR).free
            if free < min_free_gib * (1024 ** 3):
                raise RuntimeError(
                    f"Backfill halted safely: less than {min_free_gib} GiB disk free"
                )

            marked = db.mark_items_for_model(config.MODEL_NAME, limit=batch_size)
            if not marked:
                raise RuntimeError("Incomplete index but no eligible items were queued")
            scanner._run_preview(batch_size)
            scanner._run_embed(batch_size, keep_previews=False)
            current = _remaining(config.MODEL_NAME)
            round_number += 1
            print(
                f"Backfill batch {round_number}: {marked} queued, "
                f"{previous-current} completed, {current} remaining", flush=True,
            )
            if current >= previous:
                raise RuntimeError("Backfill made no progress; inspect failed media before retrying")
            previous = current
        print("EmbeddingGemma 2 index complete for all decodable media.", flush=True)
        return 0
    finally:
        unload_shared_embedder()
        db.close()
        os.close(fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--min-free-gib", type=int, default=_MIN_FREE_GIB)
    args = parser.parse_args()
    return run(batch_size=args.batch_size, max_batches=args.max_batches,
               min_free_gib=args.min_free_gib)


if __name__ == "__main__":
    raise SystemExit(main())
