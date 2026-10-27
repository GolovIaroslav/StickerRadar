"""
app/sender.py — send stickers/GIFs via aiogram, caching bot_file_id in DB.

First send: upload local file -> receive bot file_id -> cache in DB.
Subsequent sends: reuse cached file_id.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.types import FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup

from app import config, db
from app.search import SearchResult

log = logging.getLogger(__name__)


@dataclass
class DeliveryDiagnostics:
    attempted: int = 0
    skipped_history: int = 0
    skipped_duplicate: int = 0
    persistence_failures: int = 0
    failures: dict[str, int] = field(default_factory=dict)

    def record_failure(self, reason: str) -> None:
        self.failures[reason] = self.failures.get(reason, 0) + 1


def _failure_reason(exc: Exception) -> str:
    if isinstance(exc, TelegramNetworkError):
        return "network_error"
    if isinstance(exc, TelegramRetryAfter):
        return "telegram_rate_limit"
    if isinstance(exc, TelegramServerError):
        return "telegram_server_error"
    if isinstance(exc, TelegramAPIError):
        return "telegram_rejection"
    if isinstance(exc, FileNotFoundError):
        return "missing_file"
    return "local_error"


def _note_failure(reasons: list[str] | None, reason: str) -> None:
    if reasons is not None:
        reasons.append(reason)


async def _retry_transient_send(send: Callable[[], Awaitable[Any]]) -> Any:
    """Retry at most once; never immediately retry a long Telegram flood wait."""
    for attempt in range(2):
        try:
            return await send()
        except TelegramRetryAfter as exc:
            if attempt or exc.retry_after > 10:
                raise
            await asyncio.sleep(max(1, exc.retry_after))
        except (TelegramNetworkError, TelegramServerError):
            if attempt:
                raise
            # A timed-out request might already have sent its message.
            # Keep retries bounded to avoid excessive duplicate sends.
            await asyncio.sleep(0.75)
    raise RuntimeError("Unreachable send retry state")


def _invalid_cached_file_id(exc: TelegramBadRequest) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in (
        "wrong file identifier", "file_id_invalid", "wrong file_id",
        "file reference expired", "file is unavailable",
    ))


def _pack_markup(result: SearchResult) -> InlineKeyboardMarkup | None:
    """Inline button showing the sticker's pack; opens it when tapped."""
    if not result.set_short_name:
        return None
    title = result.set_title or result.set_short_name
    if len(title) > 60:
        title = title[:57] + "…"
    button = InlineKeyboardButton(
        text=f"📦 {title}",
        url=f"https://t.me/addstickers/{result.set_short_name}",
    )
    return InlineKeyboardMarkup(inline_keyboard=[[button]])


async def send_result(
    bot: Bot, chat_id: int, result: SearchResult,
    *, failure_reasons: list[str] | None = None,
) -> bool:
    """
    Send a single SearchResult to chat_id.
    Returns True on success, False on failure.
    """
    if result.bot_cache_status == "cached" and result.bot_file_id:
        success = await _send_cached(
            bot, chat_id, result, failure_reasons=failure_reasons,
        )
        if success is not False:
            return success is True
        # Only an invalid cached file ID should fall through to an upload.

    if result.local_path and Path(result.local_path).exists():
        return await _send_upload(
            bot, chat_id, result, failure_reasons=failure_reasons,
        )

    log.warning("No file to send for media_id=%s", result.media_id)
    _note_failure(failure_reasons, "missing_file")
    return False


async def _send_cached(
    bot: Bot, chat_id: int, result: SearchResult,
    *, failure_reasons: list[str] | None = None,
) -> bool | None:
    markup = _pack_markup(result)
    try:
        if result.bot_send_method == "sticker":
            await _retry_transient_send(
                lambda: bot.send_sticker(chat_id, result.bot_file_id, reply_markup=markup)
            )
        else:
            await _retry_transient_send(
                lambda: bot.send_animation(chat_id, result.bot_file_id, reply_markup=markup)
            )
        return True
    except TelegramBadRequest as exc:
        if _invalid_cached_file_id(exc):
            log.warning("Invalid cached file_id for media_id=%s; retrying upload", result.media_id)
            return False
        log.warning("Cached send rejected for media_id=%s: %s", result.media_id, exc)
        _note_failure(failure_reasons, "telegram_rejection")
        return None
    except Exception as e:
        log.warning("Cached send failed for media_id=%s: %s", result.media_id, e)
        _note_failure(failure_reasons, _failure_reason(e))
        return None


async def _send_upload(
    bot: Bot, chat_id: int, result: SearchResult,
    *, failure_reasons: list[str] | None = None,
) -> bool:
    path = Path(result.local_path)
    send_method = _pick_send_method(result)
    markup = _pack_markup(result)
    try:
        if send_method == "sticker":
            msg = await _retry_transient_send(
                lambda: bot.send_sticker(chat_id, FSInputFile(path), reply_markup=markup)
            )
        else:
            msg = await _retry_transient_send(
                lambda: bot.send_animation(chat_id, FSInputFile(path), reply_markup=markup)
            )
    except Exception as exc:
        log.error("Upload failed for media_id=%s path=%s: %s", result.media_id, path, exc)
        _note_failure(failure_reasons, _failure_reason(exc))
        return False

    # Bot API already confirmed delivery. A broken cache must never turn it
    # into a reported send failure or cause an automatic duplicate upload.
    try:
        payload = msg.sticker if send_method == "sticker" else msg.animation
        db.save_bot_file_id(
            result.media_id, payload.file_id, payload.file_unique_id, send_method,
        )
    except Exception:
        log.exception("Delivered media_id=%s, but bot file_id cache update failed", result.media_id)
    return True


def _pick_send_method(result: SearchResult) -> str:
    if result.bot_send_method:
        return result.bot_send_method
    if result.media_kind == "gif":
        return "animation"
    # sticker: animated (.tgs) and video (.webm) also use send_sticker
    return "sticker"


def select_sendable_page(
    results: list[SearchResult],
    *,
    cursor: int,
    page_size: int,
    recent_media_ids: set[int],
    recent_packs: set[str],
    max_per_pack: int = 1,
) -> tuple[list[SearchResult], int]:
    """Select one page and return the next cursor over *candidates consumed*.

    A cursor based on successfully sent items is incorrect: recent-history
    filtering can skip candidates, so the next page would repeat earlier
    candidates.  The cursor therefore advances for every inspected result.
    """
    if max_per_pack < 1:
        raise ValueError("max_per_pack must be positive")
    page: list[SearchResult] = []
    seen_ids: set[int] = set()
    seen_packs: dict[str, int] = {}
    index = max(0, cursor)
    while index < len(results) and len(page) < page_size:
        result = results[index]
        index += 1
        pack = result.set_short_name or ""
        if result.media_id in recent_media_ids or result.media_id in seen_ids:
            continue
        if pack and (pack in recent_packs or seen_packs.get(pack, 0) >= max_per_pack):
            continue
        page.append(result)
        seen_ids.add(result.media_id)
        if pack:
            seen_packs[pack] = seen_packs.get(pack, 0) + 1
    return page, index


async def send_results(
    bot: Bot,
    chat_id: int,
    results: list[SearchResult],
    delay_ms: int | None = None,
    *,
    exclude_recent: bool = True,
    diagnostics: DeliveryDiagnostics | None = None,
    max_per_pack: int = 1,
) -> int:
    """
    Send all results with optional inter-message delay.
    Returns count of successfully sent items.
    """
    if delay_ms is None:
        delay_ms = config.BOT_SEND_DELAY_MS
    if max_per_pack < 1:
        raise ValueError("max_per_pack must be positive")

    recent_ids = db.recent_sent_media(chat_id) if exclude_recent else set()
    recent_packs = db.recent_sent_packs(chat_id) if exclude_recent else set()
    seen_ids: set[int] = set()
    seen_packs: dict[str, int] = {}
    sent = 0
    for result in results:
        pack = result.set_short_name or ""
        if result.media_id in recent_ids or (pack and pack in recent_packs):
            if diagnostics is not None:
                diagnostics.skipped_history += 1
            continue
        if result.media_id in seen_ids or (
            pack and seen_packs.get(pack, 0) >= max_per_pack
        ):
            if diagnostics is not None:
                diagnostics.skipped_duplicate += 1
            continue
        if diagnostics is None:
            ok = await send_result(bot, chat_id, result)
        else:
            failures: list[str] = []
            diagnostics.attempted += 1
            ok = await send_result(
                bot, chat_id, result, failure_reasons=failures,
            )
            if not ok:
                diagnostics.record_failure(failures[-1] if failures else "unknown_failure")
        if ok:
            seen_ids.add(result.media_id)
            if pack:
                seen_packs[pack] = seen_packs.get(pack, 0) + 1
            sent += 1
            try:
                db.record_sent_media(chat_id, result.media_id)
            except Exception:
                log.exception(
                    "Delivered media_id=%s, but send history write failed; stopping batch",
                    result.media_id,
                )
                if diagnostics is not None:
                    diagnostics.persistence_failures += 1
                break
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000)
    return sent
