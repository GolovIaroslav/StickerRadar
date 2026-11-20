"""Reuse a *locally cached* visual draft for byte-identical inbound stickers.

No model, OCR, Telegram access, DB writes, ranking or sending. Even a matching
draft is unreviewed and never proves the surrounding conversation is safe.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from scripts.reply_message_evidence import MessageEvidence
from scripts.reply_visual_draft_cache import (
    CacheDecision,
    VisualDraft,
    offline_visual_context,
    sha256_source,
)


@dataclass(frozen=True)
class IndexedSourceContext:
    source_id: int | None
    message: MessageEvidence
    visual: CacheDecision
    reason: str

    @property
    def production_eligible(self) -> bool:
        return False


def prepare_offline_indexed_context(
    conn: sqlite3.Connection,
    incoming_file: Path,
    cached: dict[int, VisualDraft],
    message: MessageEvidence,
    *,
    allow_assistant_drafts: bool = False,
) -> IndexedSourceContext:
    """Look up a cached source ONLY by its exact original content digest.

    DB query is by a known, validated cached ID, not by searching unrelated
    private or sealed media. The local indexed original is hashed again.
    """
    if not isinstance(message, MessageEvidence):
        raise ValueError("verified message evidence required")
    if not isinstance(cached, dict) or any(
        type(mid) is not int or mid < 1 or
        not isinstance(row, VisualDraft) or row.media_id != mid
        for mid, row in cached.items()
    ):
        raise ValueError("invalid cached visual sources")
    if conn.execute("PRAGMA query_only").fetchone()[0] != 1:
        raise ValueError("read-only SQLite connection required")

    def rejected(reason: str) -> IndexedSourceContext:
        return IndexedSourceContext(
            None, message, CacheDecision(None, None, reason), reason,
        )

    if allow_assistant_drafts is not True:
        return rejected("disabled_by_default")
    if message.has_chat_history or message.tone_known or message.risk_assessed:
        return rejected("unsupported_chat_assessment")
    digest = sha256_source(incoming_file)
    if digest is None:
        return rejected("unreadable_inbound_file")
    hits = [row for row in cached.values() if row.sha256 == digest]
    if not hits:
        return rejected("no_matching_cached_source")
    if len(hits) != 1:
        return rejected("ambiguous_cached_hash")
    mid = hits[0].media_id
    row = conn.execute(
        "SELECT sha256,local_path,media_kind,download_status,"
        "is_installed,is_favorite,is_recent FROM media_items WHERE id=?",
        (mid,),
    ).fetchone()
    if not row or (
        row[0] != digest or not row[1] or row[2] != "sticker"
        or row[3] != "ok" or not any(row[4:7])
    ):
        return rejected("stale_or_ineligible_index")
    visual = offline_visual_context(
        cached, mid, row[1], allow_assistant_drafts=True,
    )
    return IndexedSourceContext(mid, message, visual, visual.reason)
