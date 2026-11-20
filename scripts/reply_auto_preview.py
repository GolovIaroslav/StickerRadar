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
    StickerRole,
    has_readable_unclassified_ocr,
    infer_sticker_role,
)
from scripts.reply_catalog_experiment import Situation, _eligible
from scripts.reply_ocr_similarity import make_ocr_similarity_scorer

# The original IDF scorer rewards generic phrasing ("друг", "весело",
# "смешно"). Require evidence that the proposed use_when is about the
# predicted conversational act, not merely sharing those generic words.
# These are deliberately narrow lexical anchors, not learned role labels.
_ROLE_USE_WHEN_PREFIXES: dict[str, tuple[str, ...]] = {
    "goodnight": ("ноч", "спат", "сон", "засып", "засн", "усн"),
    "greeting": ("привет", "поздоров", "здравств", "встреч"),
    "thanks": ("благодар", "спасибо", "признател"),
    "question": ("вопрос", "спраш", "недоум", "непонят", "удив", "растер"),
    "insult": ("подкол", "оскорб", "груб", "возраж", "провок", "хамств", "издев", "дразн"),
    "label": ("ярлык", "самоирон", "фембо", "характерист", "обвин", "обзыв"),
    "interjection": ("восклиц", "соглас", "удив", "восторг", "громк", "шок"),
    "adult_absurd": (
        "взросл", "пошл", "непристойн", "фетиш", "бель",
        "трус", "секс", "сексу", "эрот", "порно", "груд",
    ),
    "affection": ("обним", "сердц", "любов", "влюбл", "комплимент", "нежн", "признан", "ласк"),
    "boast": ("хваст", "подкол", "понтов", "побед", "самоувер", "самодов"),
    "sad": ("груст", "подбодр", "сочув", "пожал", "расстро", "проигр", "неудач"),
    "anger": ("возмущ",),
    "smugness": ("самодоволь",),
    "exhaustion": ("устал",),
    "agreement": ("соглас", "одобр", "поддакив", "лайк", "верн"),
    "friendly": ("улыб", "застенч", "смущ", "радост", "дружелюб", "хихик"),
    "laughter": ("хохот", "смех", "смеш", "хихик", "угар"),
    "self_mockery": ("ошиб", "самоирон", "клоун", "глуп", "подкол", "кринж", "провал"),
    "embarrassment": ("смущ", "нелов", "застен", "стесня", "красне"),
    "celebration": ("побед", "праздн", "поздрав", "аплод", "успех", "восторг"),
}


def _matches_reply_role(role: str, entry: dict) -> bool:
    situations = entry.get("use_when")
    prefixes = _ROLE_USE_WHEN_PREFIXES.get(role)
    if not prefixes or not isinstance(situations, list) or not all(
        isinstance(x, str) for x in situations
    ):
        return False
    tokens = re.findall(r"[а-я]+", " ".join(situations).casefold().replace("ё", "е"))
    # Match "сладких снов" but NOT "снова хочется есть".
    return any(token.startswith(prefix) for token in tokens for prefix in prefixes) or (
        role == "goodnight" and "снов" in tokens
    )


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
    allow_adult_banter: bool = False,
    visual_role: StickerRole | None = None,
    visual_risk_topics: frozenset[str] | None = None,
) -> DraftPreview:
    """Return only provisional candidate IDs from a *sticker*, never an answer.

    Unreliable OCR and emoji alone do not establish conversation context.
    A separately supplied visual role is still an unapproved assistant draft,
    and unresolved visual risks always veto. This cannot authorize sending.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    inferred = infer_sticker_role(source_ocr)
    if visual_risk_topics:
        return DraftPreview("unknown", (), (), "unresolved_visual_risks")
    if visual_role is not None:
        # A provisional visual interpretation is not human approval. Require
        # an explicit risk assessment, and abstain on visual/text conflict.
        if visual_risk_topics is None:
            return DraftPreview("unknown", (), (), "unassessed_visual_risks")
        if inferred.reason == "ambiguous_serious_topic":
            return DraftPreview("unknown", (), (), inferred.reason)
        if visual_role.role == "unknown" or not visual_role.counter_queries:
            return DraftPreview("unknown", (), (), "unresolved_visual_meaning")
        if inferred.counter_queries and inferred.role != visual_role.role:
            return DraftPreview("unknown", (), (), "text_visual_role_conflict")
        if not inferred.counter_queries and has_readable_unclassified_ocr(source_ocr):
            return DraftPreview("unknown", (), (), "readable_ocr_unclassified")
        if not inferred.counter_queries:
            inferred = visual_role
    elif not inferred.counter_queries and inferred.reason != "ambiguous_serious_topic" and source_emoji:
        # Creator-assigned emoji is not a description of the actual image.
        # A previously unseen, textless sticker needs independently observed
        # visual meaning and risk assessment rather than emoji guessing.
        if has_readable_unclassified_ocr(source_ocr):
            return DraftPreview("unknown", (), (), "readable_ocr_unclassified")
        return DraftPreview("unknown", (), (), "unverified_visual_context")
    if not inferred.counter_queries:
        return DraftPreview(inferred.role, (), (), inferred.reason)

    # OCR and emoji do NOT prove consent or real-world context. In draft
    # previews, categorically exclude adult/dark candidates by default,
    # alongside avoid_when and quarantine gates from the shared filter.
    # An owner's opt-in permits adult suggestions only for an explicitly
    # adult source role, never for innocent emoji-only conversations.
    # This is still a private offline preview, not automatic delivery.
    source = Situation(
        scenario=source_ocr,
        adult_opt_in=allow_adult_banter is True and inferred.role == "adult_absurd",
    )
    eligible = [
        entry for entry in entries
        if _eligible(entry, source, allow_drafts=True)
    ]
    if not eligible:
        return DraftPreview(inferred.role, (), (), "no_unblocked_drafts")
    candidates = [
        entry for entry in eligible
        if _matches_reply_role(inferred.role, entry)
    ]
    if not candidates:
        return DraftPreview(inferred.role, (), (), "no_relevant_draft")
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
