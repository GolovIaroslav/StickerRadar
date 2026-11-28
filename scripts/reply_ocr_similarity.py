"""OCR-tolerant candidate lookup for offline reply experiments.

The scorer is deliberately about *topical evidence*, NOT conversational
appropriateness. It returns zero when the query has no distinguishing overlap.
Never use it by itself to approve a reply or infer the sender's mental state.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable

FIELD_WEIGHTS = {
    "use_when": 4.0,
    "tags": 2.0,
    "description": 0.75,
    "text": 0.35,
}


def _grams(parts: Iterable[str]) -> frozenset[str]:
    """Capture rare Cyrillic substrings even inside merged OCR tokens."""
    result = set()
    for part in parts:
        text = unicodedata.normalize("NFKC", str(part)).casefold().replace("ё", "е")
        for word in re.findall(r"[^\W_]+", text):
            if len(word) < 4:
                continue
            for length in (4, 5):
                if len(word) >= length:
                    result.update(
                        word[i : i + length]
                        for i in range(len(word) - length + 1)
                    )
    return frozenset(result)


def _field_parts(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return value
    return []


def make_ocr_similarity_scorer(entries: list[dict]) -> Callable[[list[str], dict], float]:
    """Build an IDF-normalized n-gram matcher with use_when priority.

    Matches words from the source as *context* in use_when; the candidate
    caption itself is given lower weight to avoid promoting source echoes.
    No avoid_when text is used to boost relevance.
    """
    if not entries:
        return lambda tokens, entry: 0.0
    index = {}
    df = Counter()
    for entry in entries:
        mid = int(entry["media_id"])
        if mid in index:
            raise ValueError(f"duplicate media_id: {mid}")
        fields = {field: _grams(_field_parts(entry.get(field)))
                  for field in FIELD_WEIGHTS}
        index[mid] = fields
        df.update(set().union(*fields.values()))
    count = len(entries)
    idf = {gram: 1 + math.log((count + 1) / (freq + 1))
           for gram, freq in df.items()}

    def scorer(query_tokens: list[str], entry: dict) -> float:
        tokens = _grams(query_tokens)
        if not tokens:
            return 0.0
        fields = index.get(int(entry["media_id"]))
        if not fields:
            return 0.0
        total = sum(idf.get(g, 1) for g in tokens)
        if total <= 0:
            return 0.0
        numerator = sum(
            weight * sum(idf.get(g, 1) for g in tokens & fields[field])
            for field, weight in FIELD_WEIGHTS.items()
        )
        return round(numerator / total, 6)

    return scorer
