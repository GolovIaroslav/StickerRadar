from __future__ import annotations

import asyncio
import hashlib
import shutil
import sqlite3
from pathlib import Path

from telethon.errors import FloodWaitError

from app import config, db
from app.errors import DownloadError

_MIN_FREE_BYTES = 2 * 1024 ** 3
_MAX_MEDIA_BYTES = 64 * 1024 ** 2
_MAX_FLOOD_WAIT = 120


def local_path(
    media_kind: str,
    sticker_format: str | None,
    tg_document_id: str,
    file_ext: str,
) -> Path:
    if media_kind == "gif":
        return config.MEDIA_DIR / "gifs" / f"{tg_document_id}{file_ext}"
    fmt = sticker_format if sticker_format in ("static", "animated", "video") else "static"
    return config.MEDIA_DIR / "stickers" / fmt / f"{tg_document_id}{file_ext}"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


async def download_one(
    client,
    row: sqlite3.Row,
    sem: asyncio.Semaphore,
    label: str = "",
) -> None:
    media_id: int = row["id"]
    dest = local_path(
        row["media_kind"],
        row["sticker_format"],
        row["tg_document_id"],
        row["file_ext"],
    )

    async with sem:
        if label:
            print(label)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dest.parent).free < _MIN_FREE_BYTES:
            db.mark_download_failed(media_id, "less than 2 GiB of disk space available")
            return

        partial = dest.with_name(dest.name + ".part")
        for attempt in range(2):
            try:
                partial.unlink(missing_ok=True)
                await client.download_document(
                    tg_document_id=row["tg_document_id"],
                    access_hash=row["access_hash"],
                    file_reference=bytes(row["file_reference"]),
                    dest_path=partial,
                )
                size = partial.stat().st_size
                if not 0 < size <= _MAX_MEDIA_BYTES:
                    raise DownloadError(f"invalid or oversized media ({size} bytes)")
                sha = compute_sha256(partial)
                partial.replace(dest)
                db.mark_download_ok(media_id, str(dest), sha, size)
                return
            except DownloadError as exc:
                partial.unlink(missing_ok=True)
                flood = exc.__cause__
                if isinstance(flood, FloodWaitError) and attempt == 0 and flood.seconds <= _MAX_FLOOD_WAIT:
                    await asyncio.sleep(flood.seconds + 1)
                    continue
                db.mark_download_failed(media_id, str(exc))
                return
            except (OSError, TypeError, ValueError) as exc:
                partial.unlink(missing_ok=True)
                db.mark_download_failed(media_id, f"{type(exc).__name__}: {exc}")
                return
