"""Provenance-only context available in one Telegram bot message.

No message fetching, persistence, semantic inference or live integration.
A reply-to message is a single observed reference, NOT chat history.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MessageEvidence:
    media_location: str
    media_caption: str | None
    owner_text: str | None
    reply_parent_text: str | None
    is_forwarded: bool
    has_chat_history: bool = False
    tone_known: bool = False
    risk_assessed: bool = False


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    # Reject control/format characters rather than silently changing meaning.
    if any(
        unicodedata.category(ch) in ("Cf", "Cs")
        or (ord(ch) < 32 and ch not in "\r\n\t")
        for ch in value
    ):
        return None
    compact = " ".join(value.split())
    return compact if 0 < len(compact) <= 240 else None


def _contains_media(message: Any, selected: Any) -> bool:
    return any(
        getattr(message, field, None) is selected
        for field in ("sticker", "animation", "document")
    )


def extract_message_evidence(message: Any, selected_media: Any) -> MessageEvidence:
    """Classify observed text adjacent to an already-selected target media.

    The calling bot must first select a supported sticker/GIF and authorize
    the owner. This adapter does not verify MIME type or fetch prior messages.
    """
    if selected_media is None:
        raise ValueError("selected media is missing")
    parent = getattr(message, "reply_to_message", None)
    if _contains_media(message, selected_media):
        media_message = message
        location = "attached"
    elif parent is not None and _contains_media(parent, selected_media):
        media_message = parent
        location = "replied_to"
    else:
        raise ValueError("selected media is not in the observed message")

    reply_parent_text = None
    if location == "attached" and parent is not None and not any(
        getattr(parent, field, None) is not None
        for field in ("sticker", "animation", "document")
    ):
        reply_parent_text = _text(getattr(parent, "text", None))

    return MessageEvidence(
        media_location=location,
        media_caption=_text(getattr(media_message, "caption", None)),
        owner_text=(
            _text(getattr(message, "text", None))
            if location == "replied_to" else None
        ),
        reply_parent_text=reply_parent_text,
        is_forwarded=getattr(media_message, "forward_origin", None) is not None,
    )
