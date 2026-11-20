"""Two-sided reply-move hypotheses for offline, assistant-annotated examples.

OCR alone does not prove actual chat tone, safety or relevance.
NEVER integrate this preview directly into Telegram auto-send.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class MoveCandidate:
    media_id: int
    reply_move: str
    relation: str
    human_relevance_graded: bool = False


@dataclass(frozen=True)
class MovePreview:
    source_act: str
    candidates: tuple[MoveCandidate, ...]
    reason: str
    production_eligible: bool = False


# Both the source speech-act AND the reply annotation must be explicit.
# Contextual matches remain ungraded hypotheses, not approved replies.
_SOURCE_TO_MOVE = {
    "goodnight": ("goodnight_wish", "explicit_reciprocal_wish"),
    "gratitude": ("affectionate_acknowledgment", "context_dependent_affection"),
}


def _source_act(source_ocr: str) -> str:
    if not isinstance(source_ocr, str) or not 1 <= len(source_ocr) <= 180:
        return "unknown"
    text = unicodedata.normalize("NFKC", source_ocr).casefold().replace("ё", "е")
    # A question like "Спокойной ночи?" is not an unequivocal farewell.
    if "?" in text:
        return "unknown"
    text = re.sub(r"[!.…]+\s*$", "", text.strip())
    if re.fullmatch(r"(?:спокойной|доброй)\s+ночи", text):
        return "goodnight"
    # Gratitude is *not* evidence that a hug is funny or welcomed.
    if re.fullmatch(r"спасибо(?:\s+за\s+[а-я]{3,18}(?:\s+[а-я]{3,18})?)?", text):
        return "gratitude"
    return "unknown"


def preview_reply_moves(
    source_id: int,
    source_ocr: str,
    annotations: Sequence[dict],
    *,
    source_risk_topics: frozenset[str] | None = None,
    source_evidence: str = "unknown",
) -> MovePreview:
    """Offer ungraded relation hypotheses from a previously inspected source.

    Only source_evidence='assistant_visual_audit' permits this OFFLINE probe.
    It is deliberately not a live system route and never authorizes sending.
    """
    if type(source_id) is not int or source_id < 1:
        raise ValueError("invalid source media ID")
    if not isinstance(annotations, (list, tuple)):
        raise ValueError("expected sequence of frozen reply-move annotations")
    if source_evidence != "assistant_visual_audit":
        return MovePreview("unknown", (), "unverified_source")
    if not isinstance(source_risk_topics, frozenset):
        return MovePreview("unknown", (), "unassessed_source_risk")
    if source_risk_topics:
        return MovePreview("unknown", (), "source_risk")

    act = _source_act(source_ocr)
    if act not in _SOURCE_TO_MOVE:
        return MovePreview("unknown", (), "unknown_source_act")
    expected, relation = _SOURCE_TO_MOVE[act]
    result: list[MoveCandidate] = []
    seen: set[int] = set()
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        mid = annotation.get("media_id")
        risks = annotation.get("risk_topics")
        if (
            type(mid) is not int or mid < 1 or mid == source_id or mid in seen
            or annotation.get("relation_type") != "conditional_reply"
            or annotation.get("reply_move") != expected
            or annotation.get("confidence") not in ("high", "medium")
            or not isinstance(risks, list) or risks
            or annotation.get("human_reviewed") is not False
            or annotation.get("production_eligible") is not False
            or not isinstance(annotation.get("hypothetical_source_trigger"), str)
            or not annotation["hypothetical_source_trigger"].strip()
        ):
            continue
        seen.add(mid)
        result.append(MoveCandidate(mid, expected, relation))
    return MovePreview(
        act, tuple(result),
        "ungraded_offline_candidates" if result else "no_explicit_move_match",
    )
