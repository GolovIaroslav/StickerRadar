"""Offline-only gates for a scenario-tagged reaction catalogue.

No bot integration, SQLite writes, network or model dependencies. Candidate
scoring is injected so a caller can reuse reaction-library's existing IDF
scorer rather than adding a second retrieval implementation.

This is NOT a classifier of genuine distress. A raw OCR quote, an unreviewed
VLM description or absent risk assessment must never establish safe context.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_STOP = {
    "а", "в", "во", "все", "да", "для", "и", "из", "к", "как", "на", "не",
    "но", "о", "об", "от", "по", "под", "при", "с", "со", "то", "у", "что",
    "это", "я", "ты", "он", "она", "мы", "вы", "они",
}
_SEXUAL = (
    "мастурб", "дроч", "трах", "секс", "порн", "сись", "минет",
    "трусы", "трусик", "трусах", "трусов", "вздроч", "эрот",
    "сексуал", "пошл",
)
_DARK = ("умер", "умира", "смерт", "мертв", "похорон", "труп", "суиц", "убий")


@dataclass(frozen=True)
class Situation:
    """Verified meaning of the *conversation*, NOT extracted meme OCR.

    evidence='fixture' is permitted only with allow_drafts=True for offline
    probes. An automatic classifier may not set evidence='human_reviewed'.
    """

    scenario: str
    evidence: str = "unknown"
    tone: str = "unknown"
    risk_topics: frozenset[str] | None = None
    adult_opt_in: bool = False
    dark_opt_in: bool = False


@dataclass(frozen=True)
class Decision:
    media_ids: tuple[int, ...]
    reason: str
    scores: tuple[float, ...] = ()


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def _words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[^\W_]+", _normalized(text))
        if len(w) >= 3 and w not in _STOP
    }


def _avoid_matches(scenario: str, avoid_when: object) -> bool:
    """Conservative lexical veto; not an exhaustive semantic safety check."""
    if not isinstance(avoid_when, list):
        return True  # Malformed metadata is not safe to serve.
    scene = _words(scenario)
    collapsed = " ".join(_normalized(scenario).split())
    for phrase in avoid_when:
        if not isinstance(phrase, str) or not phrase.strip():
            return True
        norm = " ".join(_normalized(phrase).split())
        if norm in collapsed:
            return True
        forbidden = _words(phrase)
        overlap = len(scene & forbidden)
        if len(forbidden) >= 2 and overlap >= 2 and overlap / len(forbidden) >= 0.60:
            return True
    return False


def _content(entry: dict) -> str:
    """Exclude avoid_when from content classification: it describes prohibitions."""
    return _normalized(" ".join([
        str(entry.get("description") or ""),
        str(entry.get("text") or ""),
        *[str(v) for v in entry.get("tags", [])],
    ]))


def _eligible(entry: dict, source: Situation, allow_drafts: bool) -> bool:
    if entry.get("tag_status") == "quarantine":
        return False
    if "avoid_when" not in entry:
        return False
    if not allow_drafts and not (
        entry.get("human_reviewed") is True
        and entry.get("production_eligible") is True
    ):
        return False
    humor = entry.get("humor_mechanisms") or []
    content = _content(entry)
    if not source.adult_opt_in and (
        "sexual-innuendo" in humor or any(lexeme in content for lexeme in _SEXUAL)
    ):
        return False
    if not source.dark_opt_in and (
        "gallows-humor" in humor or any(lexeme in content for lexeme in _DARK)
    ):
        return False
    return not _avoid_matches(source.scenario, entry.get("avoid_when", []))


def rank_reactions(
    entries: Sequence[dict],
    source: Situation,
    query_tokens: Sequence[str],
    scorer: Callable[[list[str], dict], float],
    *,
    allow_drafts: bool = False,
    limit: int = 10,
) -> Decision:
    """Rank only explicitly verified, safe-to-preview reaction candidates.

    The function cannot infer real-world seriousness from quoted sticker text.
    Tests may use evidence='fixture' ONLY in draft preview mode. Runtime
    callers must use independently human-reviewed entries and context.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    if source.evidence != "human_reviewed" and not (
        allow_drafts and source.evidence == "fixture"
    ):
        return Decision((), "unverified_context")
    if not source.scenario.strip():
        return Decision((), "unverified_context")
    if source.risk_topics is None:
        return Decision((), "unassessed_risks")
    # Any unrecognized/novel risk label is still a risk; fail closed.
    if source.risk_topics:
        return Decision((), "sensitive_context")
    if source.tone != "playful":
        return Decision((), "not_playful")

    scored: list[tuple[float, int]] = []
    seen: set[int] = set()
    for entry in entries:
        mid = int(entry["media_id"])
        if mid in seen or not _eligible(entry, source, allow_drafts):
            continue
        seen.add(mid)
        score = float(scorer(list(query_tokens), entry))
        if not math.isfinite(score) or score <= 0:
            continue
        scored.append((score, mid))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    top = scored[:limit]
    return Decision(
        tuple(mid for _, mid in top),
        ("preview_only" if allow_drafts else "eligible") if top else "no_safe_match",
        tuple(score for score, _ in top),
    )
