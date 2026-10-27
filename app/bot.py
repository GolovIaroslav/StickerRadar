"""
app/bot.py — aiogram bot handlers (Phase G).
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sqlite3
import tempfile
from functools import partial
from html import escape
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.filters import Command
from aiogram.types import (
    Animation,
    BotCommand,
    CallbackQuery,
    Document,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    Sticker,
    TelegramObject,
)

from app import config, db

log = logging.getLogger(__name__)
router = Router()

_sync_lock = asyncio.Lock()

# button_msg_id → (query, candidate_cursor, already_shown)
_more_state: dict[int, tuple[str, int, int]] = {}
_MORE_STATE_MAX = 200
# (chat_id, button_message_id) -> (ranked reply candidates, cursor, shown)
_reply_more_state: dict[tuple[int, int], tuple[list, int, int]] = {}
_REPLY_MORE_STATE_MAX = 200
_REPLY_PAGE_SIZE = 10
_REPLY_CANDIDATE_LIMIT = 50


def _acquire_sync_disk_lock() -> int | None:
    """Coordinate /sync with the separate background embedding worker."""
    try:
        import fcntl
    except ImportError:
        return -1  # No Linux flock-based worker on Windows.
    config.ensure_dirs()
    fd = os.open(config.DATA_DIR / "model-backfill.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


async def _send_more_button(bot: Bot, chat_id: int, query: str, cursor: int, shown: int) -> None:
    markup = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="🔍 More 10", callback_data="more"),
    ]])
    msg = await bot.send_message(chat_id, f"Shown: {shown}", reply_markup=markup)
    _more_state[msg.message_id] = (query, cursor, shown)
    if len(_more_state) > _MORE_STATE_MAX:
        _more_state.pop(next(iter(_more_state)))


class OwnerOnlyMiddleware(BaseMiddleware):
    """Silently drop all updates not originating from OWNER_USER_ID."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        if user is None or user.id != config.OWNER_USER_ID:
            return
        return await handler(event, data)


def _owner_only(message: Message) -> bool:
    return message.from_user is not None and message.from_user.id == config.OWNER_USER_ID


def _cuda_context_active() -> bool:
    """Whether this process retains a PyTorch CUDA context after unloading."""
    try:
        import torch
        return torch.cuda.is_initialized()
    except Exception:
        return False


def _is_systemd_managed() -> bool:
    """A systemd restart is the only way to release a process CUDA context."""
    return bool(os.environ.get("INVOCATION_ID"))


def _schedule_process_restart() -> None:
    """Exit after the Telegram response has had a moment to be delivered."""
    loop = asyncio.get_running_loop()
    loop.call_later(1, os.kill, os.getpid(), signal.SIGTERM)


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    if not _owner_only(message):
        return
    await message.answer(
        "👋 StickerRadar\n\n"
        "Semantic search over your Telegram stickers and saved GIFs.\n\n"
        "First time? Run /sync to build the index — it downloads your stickers "
        "and builds a vector search index. Takes a few minutes.\n\n"
        "After that, just type anything to search:\n"
        "  <i>crying cat</i>  ·  <i>smug</i>  ·  <i>laughing</i>  ·  <i>facepalm</i>\n\n"
        "/sync — index stickers\n"
        "/gif — search only GIFs\n"
        "/sticker — search only stickers\n"
        "/status — index stats\n"
        "/models — model status and install commands\n"
        "/help — tips",
        parse_mode="HTML",
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    if not _owner_only(message):
        return
    ocr_tip = (
        "\n\n🔤 <b>Text on stickers</b> — OCR is enabled. "
        "Search by words printed on stickers:\n"
        "  <i>lol</i>  ·  <i>nope</i>  ·  <i>omg</i>  ·  <i>why</i>"
        if config.OCR_ENABLED else ""
    )
    await message.answer(
        "💡 <b>How to search</b>\n\n"
        "Any text message = search query. Examples:\n\n"
        "<b>By mood / action:</b>\n"
        "  <i>laughing</i>  ·  <i>crying</i>  ·  <i>angry</i>  ·  <i>hug</i>\n\n"
        "<b>By description:</b>\n"
        "  <i>sad cat</i>  ·  <i>thumbs up</i>  ·  <i>anime girl surprised</i>"
        f"{ocr_tip}\n\n"
        "<b>Only GIFs:</b> <code>/gif sleepy white cat</code>\n"
        "<b>Only stickers:</b> <code>/sticker laughing cat</code>\n"
        "You can also type <code>gif: sleepy white cat</code>.\n\n"
        "Results are ranked by visual similarity + text match. "
        "Up to 3 stickers per pack per query.\n\n"
        "If the model disappeared after clearing the cache, send /models: the bot "
        "will show the exact install command.",
        parse_mode="HTML",
    )


@router.message(Command("status"))
async def cmd_status(message: Message) -> None:
    if not _owner_only(message):
        return
    counts = db.get_status_counts()
    active_embeddings = db.count_embeddings_for_model(config.MODEL_NAME)
    model_indexed, model_total = db.model_index_progress(config.MODEL_NAME)
    ocr_line = f"  OCR text:     {counts['ocr']}\n" if config.OCR_ENABLED else ""
    await message.answer(
        f"Index status:\n"
        f"  Total media:  {counts['total']}\n"
        f"  Downloaded:   {counts['downloaded']}\n"
        f"  Previewed:    {counts['previewed']}\n"
        f"  Embedded:     {counts['embedded']}\n"
        f"  Active model: {model_indexed}/{model_total} media indexed "
        f"({active_embeddings} frames)\n"
        f"  Model name:   {config.MODEL_NAME}\n"
        f"{ocr_line}"
        f"  Failed:       {counts['failed']}"
    )


@router.message(Command("models"))
async def cmd_models(message: Message) -> None:
    if not _owner_only(message):
        return
    from app.model_artifacts import ARTIFACTS, artifact_ready, get_artifact, resolve_model_path
    from app.model_installer import (
        install_command,
        installation_hint,
        installation_id_for_model,
    )

    active_id = installation_id_for_model(config.MODEL_NAME)
    active_artifact = get_artifact(active_id)
    active_ready = (
        artifact_ready(active_artifact)
        if active_artifact is not None and active_artifact.key == "embedding:embeddinggemma2-gguf"
        else resolve_model_path(config.MODEL_NAME, config.EMBEDDING_MODEL_PATH) is not None
    )
    lines = [
        "<b>🧠 StickerRadar models</b>",
        f"Active: <code>{escape(config.MODEL_NAME)}</code> "
        f"({'✅ installed' if active_ready else '❌ missing'})",
    ]
    if not active_ready:
        lines.extend([
            "",
            "Run this from the project directory:",
            f"<code>{escape(install_command(active_id))}</code>",
            "After downloading, rebuild the index once:",
            "<code>uv run python -m app sync --reindex</code>",
        ])

    lines.extend(["", "<b>Additional artifacts</b>"])
    for artifact in ARTIFACTS:
        if artifact.capability == "embedding":
            ready = resolve_model_path(artifact.source) is not None
        else:
            ready = artifact_ready(artifact)
        marker = "✅" if ready else "⬜"
        lines.append(f"{marker} <code>{escape(artifact.key)}</code> — {artifact.size}")
        if not ready:
            lines.append(f"  <code>{escape(installation_hint(artifact.key))}</code>")
    lines.append("\nModels are never downloaded during search; use the command above explicitly.")
    await message.answer("\n".join(lines), parse_mode="HTML")


@router.message(Command("unload"))
async def cmd_unload(message: Message) -> None:
    if not _owner_only(message):
        return

    def unload_models() -> tuple[bool, bool]:
        from app.embeddings import unload_shared_embedder
        from app.text_embed import unload_shared_text_embedder

        return unload_shared_embedder(), unload_shared_text_embedder()

    image_unloaded, text_unloaded = await asyncio.get_running_loop().run_in_executor(
        None, unload_models
    )
    unloaded = []
    if image_unloaded:
        unloaded.append("image embedding model")
    if text_unloaded:
        unloaded.append("text embedding server")
    cuda_context_active = _cuda_context_active()
    if unloaded:
        response = "🧹 Unloaded from RAM/VRAM: " + ", ".join(unloaded) + "."
    else:
        response = "No StickerRadar model was loaded."

    if cuda_context_active:
        if _is_systemd_managed():
            response += " Restarting the bot to release the remaining CUDA context."
        else:
            response += " The remaining CUDA context is released when the bot process exits."
    await message.answer(response)

    if cuda_context_active and _is_systemd_managed():
        _schedule_process_restart()


@router.message(Command("pipeline"))
async def cmd_pipeline(message: Message) -> None:
    if not _owner_only(message):
        return
    args = (message.text or "").split()[1:]
    for item in args:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key, value = key.lower(), value.lower()
        if key == "ocr" and value in {"off", "none"}:
            config.OCR_ENABLED, config.OCR_BACKEND = False, "off"
        elif key == "vlm" and value in {"off", "none"}:
            config.VLM_ENABLED, config.VLM_BACKEND = False, "none"
        elif key == "vlm" and value in {"internvl", "qwen"}:
            config.VLM_ENABLED, config.VLM_BACKEND = True, value
    await message.answer(
        "<b>Pipeline</b>\n"
        f"OCR: <code>{config.OCR_BACKEND}</code> ({'on' if config.OCR_ENABLED else 'off'})\n"
        f"VLM: <code>{config.VLM_BACKEND}</code> ({'on' if config.VLM_ENABLED else 'off'})\n"
        "\nExamples: <code>/pipeline ocr=off vlm=off</code>, <code>/pipeline vlm=qwen</code>\n"
        "Runtime changes are temporary; install artifacts explicitly via CLI.",
        parse_mode="HTML",
    )


@router.message(Command("sync"))
async def cmd_sync(message: Message, bot: Bot, tg_client) -> None:
    if not _owner_only(message):
        return

    if _sync_lock.locked():
        await message.answer("Sync already in progress.")
        return

    status_msg = await message.answer("Sync started…")

    async def update(text: str) -> None:
        try:
            await status_msg.edit_text(text)
        except Exception:
            pass

    loop = asyncio.get_running_loop()
    async with _sync_lock:
        sync_fd: int | None = None
        try:
            sync_fd = _acquire_sync_disk_lock()
            if sync_fd is None:
                await update(
                    "Visual indexing is already running in a separate process. "
                    "Wait for it to finish before starting /sync."
                )
                return
            from app.scanner import (
                _run_download,
                _run_embed,
                _run_metadata_sync,
                _run_ocr,
                _run_preview,
                _run_text_embed_backfill,
            )

            db.requeue_failed_pipeline_items()
            await update("Syncing metadata…")
            await _run_metadata_sync(None, client=tg_client)
            c = db.get_status_counts()
            await update(f"Metadata: {c['total']} items\nDownloading files…")

            await _run_download(None, client=tg_client)
            c = db.get_status_counts()

            # Flag items that lack embeddings for the active model (handles model change).
            db.mark_items_for_model(config.MODEL_NAME)

            await update(
                f"Metadata: {c['total']} items\n"
                f"Downloaded: {c['downloaded']}\n"
                f"Extracting previews…"
            )

            await loop.run_in_executor(None, _run_preview, None)
            c = db.get_status_counts()

            if config.OCR_ENABLED:
                await update(
                    f"Metadata: {c['total']} items\n"
                    f"Downloaded: {c['downloaded']}  Previewed: {c['previewed']}\n"
                    f"Running OCR…"
                )
                await loop.run_in_executor(None, _run_ocr, None)
                c = db.get_status_counts()

            await update(
                f"Metadata: {c['total']} items\n"
                f"Downloaded: {c['downloaded']}  Previewed: {c['previewed']}\n"
                f"Building embeddings…"
            )

            await loop.run_in_executor(None, _run_embed, None)
            if config.TEXT_EMBED_ENABLED:
                await loop.run_in_executor(None, _run_text_embed_backfill, None)
            c = db.get_status_counts()
            from app.search import invalidate_cache
            invalidate_cache()
            ocr_line = f"  OCR:      {c['ocr']}\n" if config.OCR_ENABLED else ""
            await update(
                f"Sync complete.\n"
                f"  Total:    {c['total']}\n"
                f"  Embedded: {c['embedded']}\n"
                f"{ocr_line}"
                f"  Failed:   {c['failed']}"
            )
        except Exception as e:
            log.exception("Sync failed")
            await update(f"Sync failed: {e}")
        finally:
            if sync_fd is not None and sync_fd >= 0:
                os.close(sync_fd)


def _is_gif_document(document: Document | None) -> bool:
    if document is None:
        return False
    return document.mime_type == "image/gif" or (document.file_name or "").lower().endswith(".gif")


def _select_visual_target(message: Message) -> Sticker | Animation | Document | None:
    """Prefer attached media; a text reply may target sticker, animation, or GIF document."""
    targets = (message, getattr(message, "reply_to_message", None))
    for target in targets:
        if target is None:
            continue
        sticker = getattr(target, "sticker", None)
        if sticker:
            return sticker
        animation = getattr(target, "animation", None)
        if animation:
            return animation
        document = getattr(target, "document", None)
        if _is_gif_document(document):
            return document
    return None


def _inbound_suffix(media: Sticker | Animation | Document) -> str:
    """Choose a real extension so the temporary frame renderer identifies Telegram media."""
    if hasattr(media, "is_animated"):
        if media.is_animated:
            return ".tgs"
        if media.is_video:
            return ".webm"
        return ".webp"
    filename = media.file_name
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix:
            return suffix
    return ".gif"


def _reply_delivery_error(report: Any) -> str:
    if report.attempted == 0:
        if report.skipped_history:
            return "Ответочки найдены, но пропущены историей отправок. Telegram не вызывался."
        return "Ответочки отфильтрованы локально. Telegram не вызывался."
    descriptions = {
        "missing_file": "нет локального файла",
        "telegram_rejection": "Telegram отклонил запрос",
        "network_error": "ошибка сети",
        "telegram_server_error": "ошибка сервера Telegram",
        "telegram_rate_limit": "лимит Telegram",
        "local_error": "локальная ошибка",
        "unknown_failure": "причина неизвестна",
    }
    summary = ", ".join(
        f"{description}: {report.failures[key]}"
        for key, description in descriptions.items() if report.failures.get(key)
    )
    return f"Ответочки найдены, но не отправлены. Причины: {summary or 'не установлены'}."


def _reply_send_candidates(results: list, chat_id: int) -> list:
    """Favor novelty, but preserve a much stronger topical reply after cooldown."""
    if not results:
        return []
    recent_ids = db.recent_sent_media(chat_id)
    recent_packs = db.recent_sent_packs(chat_id)
    cooldown_ids = db.recent_sent_media_minutes(chat_id)
    eligible = [item for item in results if item.media_id not in cooldown_ids]
    fresh = [
        item for item in eligible
        if item.media_id not in recent_ids
        and (not item.set_short_name or item.set_short_name not in recent_packs)
    ]
    older = [item for item in eligible if item not in fresh]
    if not fresh:
        return older
    best = results[0]
    # A clear relevance gap beats a seven-day history veto, but never the
    # short cooldown for the exact same media.
    if best in older and best.score >= fresh[0].score + 0.05:
        older.remove(best)
        return [best, *fresh, *older]
    return [*fresh, *older]


async def _send_reply_page(
    bot: Bot, chat_id: int, candidates: list, cursor: int = 0,
) -> tuple[int, int, bool, Any]:
    """Send up to ten distinct reactions from the frozen ranked pool."""
    from app.sender import DeliveryDiagnostics, select_sendable_page, send_results

    report = DeliveryDiagnostics()
    next_cursor = cursor
    sent_total = 0
    while sent_total < _REPLY_PAGE_SIZE and next_cursor < len(candidates):
        batch, next_cursor = select_sendable_page(
            candidates, cursor=next_cursor,
            page_size=_REPLY_PAGE_SIZE - sent_total,
            recent_media_ids=set(), recent_packs=set(),
        )
        if not batch:
            break
        sent = await send_results(
            bot, chat_id, batch, exclude_recent=False, diagnostics=report,
        )
        sent_total += sent
        # Do not exhaust the collection after a Bot API outage or a failed
        # history write. A partial send can still refill from later results.
        if sent == 0 or report.persistence_failures:
            break
    has_more = next_cursor < len(candidates) and not report.persistence_failures
    return sent_total, next_cursor, has_more, report


def _reply_more_markup() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="Ещё 10 ответок", callback_data="reply_more"),
    ]])


def _remember_reply_page(
    chat_id: int, message_id: int, candidates: list, cursor: int, shown: int,
) -> None:
    _reply_more_state[(chat_id, message_id)] = (candidates, cursor, shown)
    if len(_reply_more_state) > _REPLY_MORE_STATE_MAX:
        _reply_more_state.pop(next(iter(_reply_more_state)))


async def _send_reply_more_button(
    bot: Bot, chat_id: int, candidates: list, cursor: int, shown: int,
) -> None:
    msg = await bot.send_message(
        chat_id, f"Показано ответок: {shown}", reply_markup=_reply_more_markup(),
    )
    _remember_reply_page(chat_id, msg.message_id, candidates, cursor, shown)


@router.message(F.sticker | F.animation | F.document | F.reply_to_message.sticker | F.reply_to_message.animation | F.reply_to_message.document)
async def handle_reply_media(message: Message, bot: Bot) -> None:
    """Return up to ten diverse local-library reactions to incoming or replied-to media."""
    if not _owner_only(message):
        return
    media = _select_visual_target(message)
    if media is None:
        return
    if db.count_embeddings_for_model(config.MODEL_NAME) == 0:
        await message.answer("Index for the active model is empty. Run /sync first.")
        return

    status = await message.answer("Сканирую смысл, кадры и текст…")
    try:
        with tempfile.TemporaryDirectory(prefix="stickerradar-reply-") as temp:
            incoming = Path(temp) / f"incoming{_inbound_suffix(media)}"
            await bot.download(media, destination=incoming)
            from app.inbound_media import analyze_incoming_media
            results, ocr_text = await asyncio.get_running_loop().run_in_executor(
                None, analyze_incoming_media, incoming, Path(temp), _REPLY_CANDIDATE_LIMIT
            )
        if not results:
            await status.edit_text("Не нашёл достаточно сильных ответочек в индексированной коллекции.")
            return
        try:
            candidates = _reply_send_candidates(results, message.chat.id)
        except sqlite3.Error:
            log.exception("Reply history lookup failed")
            await status.edit_text(
                "Не удалось прочитать историю отправок из SQLite. "
                "Ответки не отправлены, чтобы избежать повторов."
            )
            return
        if not candidates:
            await status.edit_text(
                "Подходящие ответки уже отправлялись за последние 15 минут. Попробуй позже."
            )
            return
        sent, cursor, has_more, diagnostics = await _send_reply_page(
            bot, message.chat.id, candidates,
        )
        if sent == 0:
            await status.edit_text(_reply_delivery_error(diagnostics))
            return
        text_note = f" Текст: <code>{escape(ocr_text[:160])}</code>" if ocr_text else ""
        history_note = (
            " История отправки не сохранилась; пакет остановлен во избежание повторов."
            if diagnostics.persistence_failures else ""
        )
        await status.edit_text(
            f"Готово: {sent} разных ответочек. Я искал реакцию, а не дубликаты сюжета."
            f"{history_note}{text_note}",
            parse_mode="HTML",
            reply_markup=_reply_more_markup() if has_more else None,
        )
        if has_more:
            _remember_reply_page(
                message.chat.id, status.message_id, candidates, cursor, sent,
            )
    except Exception as exc:
        log.exception("Reply-media analysis error")
        await status.edit_text(f"Не удалось разобрать медиа: {exc}")


def _parse_scoped_query(query: str) -> tuple[str, str | None]:
    """Keep the media filter in the original query so pagination retains it."""
    query = query.strip()
    for prefix, kind in (("gif:", "gif"), ("sticker:", "sticker")):
        if query.lower().startswith(prefix):
            return query[len(prefix):].strip(), kind
    return query, None


async def _send_query_page(
    bot: Bot,
    chat_id: int,
    query: str,
    cursor: int = 0,
) -> tuple[int, int, bool]:
    """Send one full page, expanding the candidate window around skipped items."""
    from app import search as search_mod
    from app.sender import select_sendable_page, send_results

    page_size = config.TOP_K
    # Fetch one lookahead result: a full page does not imply another page.
    candidate_limit = max(page_size, cursor + page_size) + 1
    search_query, media_kind = _parse_scoped_query(query)
    if not search_query:
        return 0, cursor, False
    sent_total = 0
    next_cursor = cursor
    results: list = []
    while sent_total < page_size:
        search_call = partial(
            search_mod.search, search_query, candidate_limit,
            media_kind=media_kind, active_only=True,
        )
        results = await asyncio.get_running_loop().run_in_executor(None, search_call)
        # Text search must not hide the best match merely because it was
        # sent in a previous query. The candidate cursor prevents repeats
        # between pages of this query.
        recent_ids: set[int] = set()
        recent_packs: set[str] = set()
        batch, next_cursor = select_sendable_page(
            results,
            cursor=next_cursor,
            page_size=page_size - sent_total,
            recent_media_ids=recent_ids,
            recent_packs=recent_packs,
            max_per_pack=3,
        )
        if batch:
            sent_now = await send_results(
                bot, chat_id, batch, exclude_recent=False, max_per_pack=3,
            )
            sent_total += sent_now
            if sent_now == 0:
                # Usually an unavailable Telegram API or missing local files.
                # Do not try every remaining indexed item on the same failure.
                log.warning("All %d selected search results failed to send", len(batch))
                return sent_total, next_cursor, False
        log.info(
            "Text search page query=%r candidate_limit=%d selected=%d sent_total=%d cursor=%d",
            query,
            candidate_limit,
            len(batch),
            sent_total,
            next_cursor,
        )
        if sent_total >= page_size:
            break
        if next_cursor < len(results):
            # A failed individual send may leave a usable lookahead candidate.
            continue
        if next_cursor >= len(results) and len(results) >= candidate_limit:
            candidate_limit += page_size
            continue
        break

    has_more = next_cursor < len(results)
    if not has_more and len(results) >= candidate_limit:
        # A partial send may consume the one lookahead candidate. Probe one
        # more item rather than showing an empty "More" page at the boundary.
        probe = partial(
            search_mod.search, search_query, candidate_limit + 1,
            media_kind=media_kind, active_only=True,
        )
        next_results = await asyncio.get_running_loop().run_in_executor(None, probe)
        has_more = len(next_results) > next_cursor
    return sent_total, next_cursor, has_more


async def _run_query(message: Message, bot: Bot, query: str) -> None:
    counts = db.get_status_counts()
    if counts["total"] == 0:
        await message.answer("No media indexed yet. Run /sync first.")
        return

    try:
        sent, cursor, has_more = await _send_query_page(bot, message.chat.id, query)
    except Exception as e:
        log.exception("Search error")
        await message.answer(f"Search error: {e}")
        return

    if sent == 0:
        if cursor == 0 and not has_more:
            await message.answer("Не нашёл результатов в индексированной коллекции.")
            return
        await message.answer("Found results but failed to send them.")
        return
    if has_more:
        await _send_more_button(bot, message.chat.id, query, cursor, sent)


@router.message(Command("gif"))
@router.message(Command("sticker"))
async def cmd_search_kind(message: Message, bot: Bot) -> None:
    if not _owner_only(message):
        return
    parts = (message.text or "").split(maxsplit=1)
    command = parts[0].lstrip("/").split("@", 1)[0].lower() if parts else ""
    if command not in {"gif", "sticker"}:
        return
    if len(parts) < 2 or not parts[1].strip():
        await message.answer(f"Use /{command} followed by a search description.")
        return
    await _run_query(message, bot, f"{command}: {parts[1].strip()}")


@router.message()
async def handle_query(message: Message, bot: Bot) -> None:
    if not _owner_only(message) or not message.text:
        return
    query = message.text.strip()
    if query:
        await _run_query(message, bot, query)


@router.callback_query(F.data == "reply_more")
async def handle_reply_more(callback: CallbackQuery, bot: Bot) -> None:
    """Page the same ranked reaction list without reprocessing the sticker."""
    if callback.from_user is None or callback.from_user.id != config.OWNER_USER_ID:
        return
    if callback.message is None:
        await callback.answer("Сессия ответок истекла.")
        return
    chat_id = callback.message.chat.id
    key = (chat_id, callback.message.message_id)
    state = _reply_more_state.pop(key, None)
    if state is None:
        await callback.answer("Сессия ответок истекла. Отправь стикер ещё раз.")
        return
    candidates, cursor, shown = state
    await callback.answer()
    try:
        await callback.message.edit_reply_markup(reply_markup=None)
    except Exception:
        log.debug("Could not remove used reply-page button", exc_info=True)

    try:
        sent, next_cursor, has_more, report = await _send_reply_page(
            bot, chat_id, candidates, cursor,
        )
    except Exception:
        log.exception("Reply pagination failed")
        await bot.send_message(chat_id, "Не удалось отправить следующую страницу ответок.")
        return
    if not sent:
        await bot.send_message(chat_id, _reply_delivery_error(report))
    elif has_more:
        await _send_reply_more_button(
            bot, chat_id, candidates, next_cursor, shown + sent,
        )


@router.callback_query(F.data == "more")
async def handle_more(callback: CallbackQuery, bot: Bot) -> None:
    state = _more_state.pop(callback.message.message_id, None)
    if not state:
        await callback.answer("Search again — the session expired.")
        return

    query, cursor, shown = state
    await callback.answer()

    try:
        await callback.message.delete()
    except Exception:
        pass

    try:
        sent, next_cursor, has_more = await _send_query_page(
            bot, callback.message.chat.id, query, cursor
        )
    except Exception as e:
        log.exception("More search error")
        await bot.send_message(callback.message.chat.id, f"Search error: {e}")
        return

    if sent == 0:
        await bot.send_message(callback.message.chat.id, "No more results.")
        return
    if has_more:
        await _send_more_button(
            bot, callback.message.chat.id, query, next_cursor, shown + sent
        )


async def register_commands(bot: Bot) -> None:
    """Register the command list shown in the Telegram chat input menu."""
    await bot.set_my_commands([
        BotCommand(command="sync",   description="Scan and index your stickers / GIFs"),
        BotCommand(command="status", description="Show index statistics"),
        BotCommand(command="gif", description="Search only saved GIFs"),
        BotCommand(command="sticker", description="Search only stickers"),
        BotCommand(command="models", description="Show model status and install commands"),
        BotCommand(command="pipeline", description="Configure OCR/VLM for this run"),
        BotCommand(command="unload", description="Unload StickerRadar models from RAM now"),
        BotCommand(command="help",   description="Usage examples and tips"),
    ])


def build_dispatcher() -> Dispatcher:
    dp = Dispatcher()
    dp.update.outer_middleware(OwnerOnlyMiddleware())
    dp.include_router(router)
    return dp
