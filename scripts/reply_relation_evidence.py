"""Conservative lexical evidence for a *directional* sticker response.

Evidence that a use_when phrase targets an incoming conversational act is
NOT evidence that the resulting sticker is funny, safe or appropriate.
Offline audit only; no automatic delivery is authorized by this module.
"""
from __future__ import annotations

import re
import unicodedata

# Only source acts for which a concrete reply-trigger is represented in the
# existing annotation catalog. A face showing anger, tiredness or smugness
# does not by itself establish what the other person has actually said.
_TRIGGERS: dict[str, tuple[str, ...]] = {
    "greeting": (
        r"ответить\s+на\s+приветств",
        r"друг\s+здоровается",
        r"\bпоздороват",
    ),
    "label": (
        r"навешивает.{0,50}\bярлык",
        r"самоиронично\s+согласиться.{0,70}характерист",
    ),
    "insult": (
        r"возразить.{0,60}подкол",
        r"ответить.{0,65}провокаци",
        r"отмахнуться.{0,65}подначк",
    ),
    "boast": (
        r"скептически\s+оценить.{0,65}хваст",
        r"отмахнуться.{0,65}хваст",
        r"подколоть.{0,65}хваст",
    ),
}


def directed_trigger_phrases(source_role: str, reply: dict) -> tuple[str, ...]:
    """Return exact use_when snippets supporting a specific reply-trigger.

    Do not mistake these snippets for a relevance score or human review.
    Unsupported/malformed role or candidate metadata fails closed.
    """
    patterns = _TRIGGERS.get(source_role) if isinstance(source_role, str) else None
    phrases = reply.get("use_when") if isinstance(reply, dict) else None
    if not patterns or not isinstance(phrases, list) or not phrases or any(
        not isinstance(s, str) or not s.strip() or len(s) > 240 for s in phrases
    ):
        return ()
    found = []
    for phrase in phrases:
        norm = unicodedata.normalize("NFKC", phrase).casefold().replace("ё", "е")
        if any(re.search(pattern, norm) for pattern in patterns):
            found.append(phrase)
    return tuple(found)
