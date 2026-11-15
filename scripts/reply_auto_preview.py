"""Local-only draft reaction previews using inferred conversational roles.

This is not an approved bot scorer. It makes explicit how an *automatic*
sticker OCR interpretation would be used with assistant-drafted reaction tags,
without claiming the owner has reviewed any candidate or the chat is safe.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from scripts.reply_auto_role import (
    has_readable_unclassified_ocr,
    infer_emoji_role,
    infer_sticker_role,
)
from scripts.reply_catalog_experiment import Situation, _eligible
from scripts.reply_ocr_similarity import make_ocr_similarity_scorer


@dataclass(frozen=True)
class DraftPreview:
    role: str
    media_ids: tuple[int, ...]
    scores: tuple[float, ...]
    reason: str


def suggest_draft_reactions(
    source_ocr: str,
    entries: Sequence[dict],
    lexical_scorer: Callable[[list[str], dict], float],
    *,
    limit: int = 3,
    source_emoji: str = "",
) -> DraftPreview:
    """Return only provisional candidate IDs from a *sticker*, never an answer.

    Zero or ambiguous OCR means no suggested matches. This function has no
    production eligibility bypass; callers must not send candidates to users.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    inferred = infer_sticker_role(source_ocr)
    if not inferred.counter_queries and inferred.reason != "ambiguous_serious_topic" and source_emoji:
        # Unknown intent in a readable sentence is NOT permission to replace
        # that sentence with a creator-assigned emoji.
        if has_readable_unclassified_ocr(source_ocr):
            return DraftPreview("unknown", (), (), "readable_ocr_unclassified")
        inferred = infer_emoji_role(source_emoji)
    if not inferred.counter_queries:
        return DraftPreview(inferred.role, (), (), inferred.reason)

    # OCR and emoji do NOT prove consent or real-world context. In draft
    # previews, categorically exclude adult/dark candidates by default,
    # alongside avoid_when and quarantine gates from the shared filter.
    source = Situation(scenario=source_ocr)
    candidates = [
        entry for entry in entries
        if _eligible(entry, source, allow_drafts=True)
    ]
    if not candidates:
        return DraftPreview(inferred.role, (), (), "no_unblocked_drafts")
    char_scorer = make_ocr_similarity_scorer(candidates)
    scores = {int(e["media_id"]): 0.0 for e in candidates}
    for query in inferred.counter_queries:
        tokens = re.findall(r"[^\W_]+", query.casefold().replace("ё", "е"))
        lexical = [float(lexical_scorer(tokens, e)) for e in candidates]
        char = [float(char_scorer(tokens, e)) for e in candidates]
        if not all(math.isfinite(x) for x in lexical + char):
            return DraftPreview(inferred.role, (), (), "invalid_score")
        max_lex = max(lexical, default=0.0)
        max_char = max(char, default=0.0)
        for entry, lex, chars in zip(candidates, lexical, char, strict=True):
            mid = int(entry["media_id"])
            combined = (
                (0.65 * max(lex, 0) / max_lex if max_lex > 0 else 0)
                + (0.35 * max(chars, 0) / max_char if max_char > 0 else 0)
            )
            scores[mid] = max(scores[mid], combined)
    ordered = sorted(
        ((score, mid) for mid, score in scores.items() if score > 0),
        key=lambda x: (-x[0], x[1]),
    )
    by_id = {int(e["media_id"]): e for e in candidates}
    used_packs: set[str] = set()
    chosen: list[tuple[int, float]] = []
    for score, mid in ordered:
        pack = by_id[mid].get("pack")
        key = str(pack) if pack else f"__single_{mid}"
        if key in used_packs:
            continue
        used_packs.add(key)
        chosen.append((mid, round(score, 6)))
        if len(chosen) == limit:
            break
    return DraftPreview(
        inferred.role,
        tuple(mid for mid, score in chosen),
        tuple(score for mid, score in chosen),
        "offline_preview_only" if chosen else "no_relevant_draft",
    )
