"""
app/search.py — hybrid BM25+vector search with Reciprocal Rank Fusion.

Pipeline:
  1. Embed query text -> cosine scores over cached frame embeddings (image-semantic leg)
  2. Embed query text -> cosine scores over cached OCR-text embeddings (text-semantic leg)
  3. FTS5 BM25 over set_title / set_short_name / emoji (metadata leg)
  4. FTS5 BM25 over OCR text extracted from frames (ocr lexical leg)
  5. Fuse ranked lists via weighted RRF, normalize, apply boosts, dedup, return top_k

If lexical legs return no results the search falls back to semantic legs only.
"""
from __future__ import annotations

import ctypes
import gc
import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from app import config, db
from app.embeddings import Embedder
from app.errors import EmbedError, ModelNotInstalled
from app.ocr import normalize_text as _ocr_normalize


def _get_embedder() -> Embedder:
    from app.embeddings import get_shared_embedder
    return get_shared_embedder()


def _get_text_embedder():
    from app.text_embed import get_shared_text_embedder
    return get_shared_text_embedder()


@dataclass
class SearchResult:
    media_id: int
    tg_document_id: str
    media_kind: str
    sticker_format: str | None
    local_path: str | None
    bot_file_id: str | None
    bot_send_method: str | None
    bot_cache_status: str
    set_short_name: str | None
    set_title: str | None
    emoji: str | None
    is_favorite: bool
    is_recent: bool
    score: float


@dataclass
class _EmbedCache:
    count: int
    text_count: int
    media_ids: list[int]
    vecs: np.ndarray
    text_media_ids: list[int]
    text_vecs: np.ndarray
    meta: dict[int, Any]
    db_changes: int = -1
    db_version: int = -1


_cache: dict[str, _EmbedCache] = {}
_last_cache_use: float = 0.0

# Calibrated on the frozen 20-case OCR corpus. Below this Qwen score, a query
# has not established enough textual evidence to let OCR semantics outrank the
# image search leg (for example, visual descriptions such as "blue hair").
_DEDICATED_TEXT_MIN_CONFIDENCE = 0.45


def invalidate_cache() -> None:
    global _last_cache_use
    _cache.clear()
    _last_cache_use = 0.0


def cache_idle_seconds() -> float:
    """Seconds since the in-memory embedding cache was last used (0 if empty)."""
    if not _cache or _last_cache_use == 0.0:
        return 0.0
    return time.monotonic() - _last_cache_use


def release_idle_cache() -> bool:
    """Clear in-memory embedding matrices and hint glibc to return freed RAM to OS."""
    if not _cache:
        return False
    invalidate_cache()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return True


def _load(model_name: str) -> _EmbedCache:
    global _last_cache_use
    _last_cache_use = time.monotonic()
    conn = db.get_conn()
    # Counts alone miss re-embedded vectors and edited metadata. total_changes
    # tracks this connection; data_version tracks commits from other connections.
    db_changes = conn.total_changes
    db_version = conn.execute("PRAGMA data_version").fetchone()[0]
    count = db.count_embeddings_for_model(model_name)
    count_text = db.count_text_embeddings_for_model(model_name)
    cached = _cache.get(model_name)
    if (cached is not None and cached.count == count and cached.text_count == count_text
            and cached.db_changes == db_changes and cached.db_version == db_version):
        return cached

    rows = conn.execute(
        """
        SELECT mi.id AS media_id, fe.vector, fe.dim,
               mi.tg_document_id, mi.media_kind, mi.sticker_format,
               mi.local_path, mi.bot_file_id, mi.bot_send_method, mi.bot_cache_status,
               mi.set_short_name, mi.set_title, mi.emoji,
               mi.is_installed, mi.is_saved_gif, mi.is_favorite, mi.is_recent, mi.ocr_text
        FROM frame_embeddings fe
        JOIN media_frames mf ON mf.id = fe.frame_id
        JOIN media_items mi  ON mi.id = mf.media_id
        WHERE fe.model_name = ?
          AND mi.embed_status = 'ok'
        ORDER BY mi.id, mf.frame_index
        """,
        (model_name,),
    ).fetchall()

    text_rows = conn.execute(
        """
        SELECT mte.media_id, mte.vector, mte.dim
        FROM media_text_embeddings mte
        JOIN media_items mi ON mi.id = mte.media_id
        WHERE mte.model_name = ?
          AND mi.embed_status = 'ok'
        ORDER BY mte.media_id
        """,
        (model_name,),
    ).fetchall()

    if not rows and not text_rows:
        entry = _EmbedCache(
            count=count,
            text_count=count_text,
            media_ids=[],
            vecs=np.empty((0, 0), dtype=np.float32),
            text_media_ids=[],
            text_vecs=np.empty((0, 0), dtype=np.float32),
            meta={},
            db_changes=db_changes,
            db_version=db_version,
        )
        _cache[model_name] = entry
        return entry

    meta: dict[int, Any] = {}
    media_ids: list[int] = []
    vecs = np.empty((0, 0), dtype=np.float32)
    if rows:
        dim = rows[0]["dim"]
        expected_bytes = dim * 4
        if len(rows[0]["vector"]) != expected_bytes:
            raise RuntimeError(
                f"frame_embeddings dtype mismatch for model {model_name!r}: "
                f"dim={dim} expects {expected_bytes} bytes but blob is {len(rows[0]['vector'])} bytes"
            )
        vecs = np.frombuffer(b"".join(r["vector"] for r in rows), dtype=np.float32).reshape(len(rows), dim).copy()
        media_ids = [r["media_id"] for r in rows]
        meta.update({r["media_id"]: r for r in rows})

    text_media_ids: list[int] = []
    text_vecs = np.empty((0, 0), dtype=np.float32)
    if text_rows:
        text_dim = text_rows[0]["dim"]
        expected_bytes = text_dim * 4
        if len(text_rows[0]["vector"]) != expected_bytes:
            raise RuntimeError(
                f"media_text_embeddings dtype mismatch for model {model_name!r}: "
                f"dim={text_dim} expects {expected_bytes} bytes but blob is {len(text_rows[0]['vector'])} bytes"
            )
        text_vecs = np.frombuffer(b"".join(r["vector"] for r in text_rows), dtype=np.float32).reshape(len(text_rows), text_dim).copy()
        text_media_ids = [r["media_id"] for r in text_rows]
        if text_media_ids:
            extra = conn.execute(
                """
                SELECT id AS media_id, tg_document_id, media_kind, sticker_format,
                       local_path, bot_file_id, bot_send_method, bot_cache_status,
                       set_short_name, set_title, emoji,
                       is_installed, is_saved_gif, is_favorite, is_recent, ocr_text
                FROM media_items
                WHERE id IN (%s)
                """ % ",".join("?" for _ in text_media_ids),
                text_media_ids,
            ).fetchall()
            meta.update({r["media_id"]: r for r in extra})

    entry = _EmbedCache(
        count=count,
        text_count=count_text,
        media_ids=media_ids,
        vecs=vecs,
        text_media_ids=text_media_ids,
        text_vecs=text_vecs,
        meta=meta,
        db_changes=db_changes,
        db_version=db_version,
    )
    _cache[model_name] = entry
    return entry


_FTS_SPECIAL = re.compile(r"[^\w\s]", re.UNICODE)


_OCR_LOOKALIKE = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х",
    "y": "у", "k": "к", "m": "м", "t": "т", "b": "в", "i": "і",
})
_OCR_SUFFIXES = (
    "иями", "ами", "ями", "ого", "ему", "ому", "ыми", "ими", "ов", "ев",
    "ам", "ям", "ах", "ях", "ой", "ый", "ий", "ая", "яя", "ое", "ее",
    "ом", "ем", "у", "ю", "а", "я", "ы", "и", "е", "о", "ь",
)


_OCR_STATE_SYNONYMS = {
    # Normalize common colloquial forms of a negative feeling before matching
    # against OCR. This keeps the expansion narrow and avoids a dependency on
    # a heavyweight query-rewrite model for ordinary Russian phrasing.
    "хуево": "плохо",
    "херово": "плохо",
    "дерьмово": "плохо",
    "паршиво": "плохо",
}


@lru_cache(maxsize=8192)
def _ocr_normalized_line(text: str) -> str:
    """Bounded cache keyed by actual OCR text, safe when an OCR value changes."""
    return " ".join(_ocr_normalize(text).split())


def _ocr_phrase_bonus(query: str, caption: str) -> float:
    """Prioritize a literal OCR phrase before broader fuzzy/semantic matches."""
    if not caption:
        return 0.0
    phrase = _ocr_normalized_line(query)
    if len(phrase.split()) < 2:
        return 0.0
    text = _ocr_normalized_line(caption)
    if phrase == text and len(phrase) >= 8:
        return 1.0
    if len(phrase) < 12:
        return 0.0
    if f" {phrase} " in f" {text} ":
        return 0.4
    return 0.0


def _ocr_caption(row: Any) -> str:
    if row is None:
        return ""
    try:
        return row["ocr_text"] or ""
    except (KeyError, IndexError):
        return ""


def _is_current_media(row: Any) -> bool:
    """Only sources still present in Telegram after the latest metadata sync."""
    if row["media_kind"] == "gif":
        return bool(row["is_saved_gif"])
    return bool(row["is_installed"] or row["is_favorite"] or row["is_recent"])


@lru_cache(maxsize=16384)
def _ocr_token_key(token: str) -> str:
    original = token.lower()
    key = original.translate(_OCR_LOOKALIKE)
    # Correct only Cyrillic-dominant OCR words. Counting characters after
    # lookalike translation would also rewrite ordinary English words.
    cyrillic = sum("\u0400" <= ch <= "\u052f" for ch in original)
    latin = sum("a" <= ch <= "z" for ch in original)
    if cyrillic >= 2 and cyrillic > latin:
        key = key.replace("h", "н")
        if key.endswith("ться"):
            key = key[:-4] + "тся"
    return _OCR_STATE_SYNONYMS.get(key, key)


# Function words are useful for natural language but create broad, meaningless
# fuzzy hits (for example, ``не`` in almost any OCR text). They must not alone
# activate the direct OCR ranking leg.
_OCR_STOPWORDS = {
    "а", "без", "бы", "в", "во", "вы", "да", "для", "до", "его", "ее", "же",
    "за", "и", "из", "их", "как", "ко", "к", "ли", "меня", "мне", "мы", "на",
    "над", "не", "ни", "но", "о", "об", "он", "она", "они", "оно", "от", "по",
    "под", "с", "себя", "со", "та", "те", "тебе", "то", "тот", "ты", "у", "эта",
    "это", "эту", "черт", "что", "я",
}
# English function words were previously treated as meaningful OCR evidence:
# "this Friday sucks" matched unrelated stickers containing only "this".
# Normalize these through the same Latin/Cyrillic OCR-lookalike mapping.
_ENGLISH_FUNCTION_WORDS = (
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "me", "my", "of", "on", "or", "our", "she", "so",
    "than", "that", "the", "their", "them", "there", "these", "they",
    "this", "those", "to", "up", "us", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "why", "will", "with",
    "would", "you", "your",
)
_OCR_STOPWORDS.update(_ocr_token_key(word) for word in _ENGLISH_FUNCTION_WORDS)


@lru_cache(maxsize=8192)
def _ocr_tokens(text: str) -> tuple[str, ...]:
    normalized = _ocr_normalize(text)
    return tuple(
        _ocr_token_key(token)
        for token in normalized.split()
        if token and _ocr_token_key(token) not in _OCR_STOPWORDS
    )


@lru_cache(maxsize=16384)
def _ocr_stem(token: str) -> str:
    for suffix in _OCR_SUFFIXES:
        if len(token) - len(suffix) >= 4 and token.endswith(suffix):
            return token[:-len(suffix)]
    return token


@lru_cache(maxsize=8192)
def _ocr_state_line(text: str) -> str:
    return " ".join(_ocr_token_key(t) for t in _ocr_normalize(text).split())


@lru_cache(maxsize=65536)
def _ocr_approx_ratio(left: str, right: str) -> float:
    """Memoize identical difflib word comparisons without changing their score."""
    from difflib import SequenceMatcher

    return SequenceMatcher(None, left, right).ratio()


def ocr_text_match_score(query: str, ocr_text: str) -> float:
    """Score useful OCR overlap, tolerant of inflection and common OCR lookalikes."""

    query_tokens = [_ocr_stem(t) for t in _ocr_tokens(query)]
    text_tokens = [_ocr_stem(t) for t in _ocr_tokens(ocr_text)]
    if not query_tokens or not text_tokens:
        return 0.0
    matched: list[float] = []
    for query_token in query_tokens:
        best = 0.0
        for text_token in text_tokens:
            if query_token == text_token:
                best = 1.0
                break
            if (
                min(len(query_token), len(text_token)) >= 4
                and (query_token in text_token or text_token in query_token)
            ):
                best = max(best, 0.82)
            elif min(len(query_token), len(text_token)) >= 4:
                ratio = _ocr_approx_ratio(query_token, text_token)
                if ratio >= 0.82:
                    best = max(best, 0.55)
        matched.append(best)
    informative = [score for token, score in zip(query_tokens, matched) if len(token) >= 4]
    if not informative:
        informative = matched
    coverage = sum(score >= 0.70 for score in informative) / len(informative)
    quality = sum(informative) / len(informative)
    phrase_bonus = 0.15 if _ocr_tokens(query) and " ".join(_ocr_tokens(query)) in " ".join(_ocr_tokens(ocr_text)) else 0.0
    # Keep function words for this very specific adjacent-token recovery: OCR
    # frequently turns the initial ``м`` in ``мне плохо`` into ``те плохо``.
    # They are intentionally excluded from generic fuzzy scoring above.
    state_query = _ocr_state_line(query)
    state_text = _ocr_state_line(ocr_text)
    state_bonus = 0.55 if "плох" in state_query and re.search(r"(?:мне|те)\s+плох", state_text) else 0.0
    return min(1.0, 0.65 * coverage + 0.25 * quality + phrase_bonus + state_bonus)


def _shadow_ocr_for_visual_candidates(media_ids: list[int]) -> dict[int, str]:
    """Read previously indexed alternate OCR without changing canonical records."""
    if not media_ids:
        return {}
    import sqlite3
    from contextlib import closing

    placeholders = ",".join("?" for _ in media_ids)
    try:
        # Independent read-only connection: never initialize/migrate the DB here.
        with closing(sqlite3.connect(
            f"file:{config.DB_PATH.resolve()}?mode=ro", uri=True,
        )) as conn:
            rows = conn.execute(
                f"""SELECT media_id, backend, text FROM ocr_shadow
                    WHERE media_id IN ({placeholders})
                      AND backend IN ('ppocrv5-eslav', 'ppocrv5-eslav-migration-v1')
                    ORDER BY CASE WHEN backend='ppocrv5-eslav' THEN 0 ELSE 1 END""",
                media_ids,
            ).fetchall()
    except sqlite3.Error as exc:
        logging.getLogger(__name__).debug("Alternate OCR unavailable: %s", exc)
        return {}

    texts: dict[int, str] = {}
    for media_id, _backend, caption in rows:
        if caption and media_id not in texts:
            texts[media_id] = caption
    return texts


def _fts_query_str(query: str, *, operator: str = "OR") -> str | None:
    clean = _FTS_SPECIAL.sub(" ", query)
    words = [
        word
        for word in clean.split()
        if word and _ocr_token_key(word) not in _OCR_STOPWORDS
    ]
    if not words:
        return None
    if operator not in {"AND", "OR"}:
        raise ValueError(f"Unsupported FTS operator: {operator}")
    return f" {operator} ".join(f'"{word}"*' for word in words)


def _fts_ranked_ids(
    query: str,
    candidate_ids: set[int],
    *,
    operator: str = "OR",
) -> list[int]:
    fts_q = _fts_query_str(query, operator=operator)
    if not fts_q:
        return []
    try:
        rows = db.get_conn().execute(
            "SELECT rowid FROM media_fts WHERE media_fts MATCH ? ORDER BY rank",
            (fts_q,),
        ).fetchall()
        return [r[0] for r in rows if r[0] in candidate_ids]
    except Exception:
        return []


def _ocr_fts_ranked_ids(
    query: str,
    candidate_ids: set[int],
    *,
    operator: str = "OR",
) -> list[int]:
    norm_q = _ocr_normalize(query)
    fts_q = _fts_query_str(norm_q, operator=operator)
    if not fts_q:
        return []
    try:
        rows = db.get_conn().execute(
            "SELECT rowid FROM media_ocr_fts WHERE media_ocr_fts MATCH ? ORDER BY rank",
            (fts_q,),
        ).fetchall()
        return [r[0] for r in rows if r[0] in candidate_ids]
    except Exception:
        return []


# This is a deliberately small romanization check for OCR homograph rescue,
# not a general-purpose transliterator or a rewrite of stored OCR text.
_OCR_LATIN_PHONETIC = {
    "a": "а", "b": "б", "c": "с", "d": "д", "e": "е", "f": "ф",
    "g": "г", "h": "х", "i": "и", "j": "й", "k": "к", "l": "л",
    "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
    "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
    "y": "у", "z": "з",
}


def _ocr_script_pair_allowed(left: str, right: str) -> bool:
    """Refuse false whole-word Latin/Cyrillic collisions such as bot/вот."""
    left_latin = bool(left) and all("a" <= ch <= "z" for ch in left)
    right_latin = bool(right) and all("a" <= ch <= "z" for ch in right)
    left_cyrillic = bool(left) and all("\u0400" <= ch <= "\u052f" for ch in left)
    right_cyrillic = bool(right) and all("\u0400" <= ch <= "\u052f" for ch in right)
    if left_latin and right_cyrillic:
        return "".join(_OCR_LATIN_PHONETIC.get(ch, ch) for ch in left) == right
    if right_latin and left_cyrillic:
        return "".join(_OCR_LATIN_PHONETIC.get(ch, ch) for ch in right) == left
    return True


def _ocr_confusable_fts_matches(
    query: str, metadata: dict[int, Any], eligible: set[int],
) -> list[int]:
    """Rescue literal Cyrillic OCR behind mixed-script or romanized query text.

    Do not scan the full corpus. Ask the existing FTS5 index for a canonical
    token spelling, then accept only whole-token, script-compatible matches.
    """
    meaningful = [
        (word, _ocr_token_key(word))
        for word in _ocr_normalize(query).split()
        if _ocr_token_key(word) not in _OCR_STOPWORDS
    ]
    if not meaningful or not any(
        len(word) >= 4 and any("a" <= ch <= "z" for ch in word)
        and word != normalized
        for word, normalized in meaningful
    ):
        return []
    canonical = " ".join(key for _, key in meaningful)
    ranked = _ocr_fts_ranked_ids(canonical, eligible, operator="AND")
    out = []
    for mid in ranked:
        caption = _ocr_normalize(_ocr_caption(metadata[mid])).split()
        if all(
            any(
                _ocr_token_key(candidate) == normalized
                and _ocr_script_pair_allowed(word, candidate)
                for candidate in caption
            )
            for word, normalized in meaningful
        ):
            out.append(mid)
    return out


# Inverse of the existing OCR visual-lookalike table. Latin phonetic words
# still have to pass _ocr_script_pair_allowed, so bot != вот.
_OCR_CYR_LOOKALIKE = {value: chr(key) for key, value in _OCR_LOOKALIKE.items()}


def _ocr_reverse_confusable_matches(
    query: str, metadata: dict[int, Any], eligible: set[int],
) -> list[int]:
    """Recover Cyrillic queries matching mixed/Latin OCR with bounded FTS5 ORs."""
    from itertools import product

    words = [
        word for word in _ocr_normalize(query).split()
        if len(word) >= 4 and _ocr_token_key(word) not in _OCR_STOPWORDS
    ]
    if not words or len(words) > 3 or not all(
        all("\u0400" <= ch <= "\u052f" for ch in word) for word in words
    ):
        return []

    groups: list[list[str]] = []
    total_terms = 0
    for word in words:
        choices = [
            (ch, _OCR_CYR_LOOKALIKE[ch]) if ch in _OCR_CYR_LOOKALIKE else (ch,)
            for ch in word
        ]
        possibilities = 1
        for option in choices:
            possibilities *= len(option)
        if possibilities > 32:
            return []
        variants = ["".join(chars) for chars in product(*choices)]
        groups.append(variants)
        total_terms += len(variants)
    if total_terms > 64 or total_terms == len(groups):
        return []

    expression = " AND ".join(
        "(" + " OR ".join(f'"{variant}"' for variant in group) + ")"
        for group in groups
    )
    try:
        rows = db.get_conn().execute(
            "SELECT rowid FROM media_ocr_fts "
            "WHERE media_ocr_fts MATCH ? ORDER BY rank",
            (expression,),
        ).fetchall()
    except Exception:
        return []

    out: list[int] = []
    for row in rows:
        mid = row[0]
        if mid not in eligible:
            continue
        tokens = _ocr_normalize(_ocr_caption(metadata[mid])).split()
        if all(
            any(
                _ocr_token_key(token) == _ocr_token_key(word)
                and _ocr_script_pair_allowed(word, token)
                for token in tokens
            )
            for word in words
        ) and not all(word in tokens for word in words):
            out.append(mid)
    return out


def _ocr_within_one_edit(left: str, right: str) -> bool:
    """Exactly one insertion, deletion, substitution or adjacent swap."""
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        different = [i for i in range(len(left)) if left[i] != right[i]]
        return (
            len(different) == 1
            or (
                len(different) == 2
                and different[1] == different[0] + 1
                and left[different[0]] == right[different[1]]
                and left[different[1]] == right[different[0]]
            )
        )
    if len(left) < len(right):
        left, right = right, left
    return any(left[:i] + left[i + 1:] == right for i in range(len(left)))


def _ocr_one_edit_fts_matches(
    query: str, metadata: dict[int, Any], eligible: set[int],
) -> list[int]:
    """Bounded long-word typo rescue without scanning every OCR string."""
    meaningful = [
        _ocr_token_key(word) for word in _ocr_normalize(query).split()
        if _ocr_token_key(word) not in _OCR_STOPWORDS
    ]
    if len(meaningful) != 1:
        return []
    word = meaningful[0]
    if not 6 <= len(word) <= 24 or not all(
        "\u0400" <= ch <= "\u052f" for ch in word
    ):
        return []
    try:
        rows = db.get_conn().execute(
            """SELECT rowid FROM media_ocr_fts WHERE media_ocr_fts MATCH ?
               ORDER BY rank LIMIT 501""",
            (f'"{word[:2]}"*',),
        ).fetchall()
    except Exception:
        return []
    if len(rows) > 500:
        return []

    found: list[int] = []
    for (mid,) in rows:
        if mid not in eligible:
            continue
        tokens = [
            _ocr_token_key(raw) for raw in _ocr_normalized_line(
                _ocr_caption(metadata[mid])
            ).split()
        ]
        if any(
            len(token) >= 6 and _ocr_within_one_edit(word, token)
            for token in tokens
        ):
            found.append(mid)
            if len(found) >= 20:
                break
    return found


def _rrf_fuse_weighted(lists: list[tuple[list[int], float]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranked, weight in lists:
        for rank, mid in enumerate(ranked, start=1):
            scores[mid] = scores.get(mid, 0.0) + weight / (k + rank)
    return scores


def _is_text_like_query(query: str) -> bool:
    tokens = [t for t in re.split(r"\s+", query.strip()) if t]
    if not tokens:
        return False
    alpha_tokens = [t for t in tokens if any(ch.isalpha() for ch in t)]
    return bool(alpha_tokens)


def _semantic_only_should_return_empty(
    query: str,
    *,
    best_sem: float,
    second_sem: float,
    best_image_sem: float,
    best_text_sem: float,
    dedicated_text_active: bool = False,
) -> bool:
    token_count = len([t for t in re.split(r"\s+", query.strip()) if t])

    if best_sem < 0.18:
        return True
    if best_sem < 0.24 and (best_sem - second_sem) < 0.015:
        return True

    if dedicated_text_active:
        # The thresholds below were calibrated against the old SigLIP OCR-text
        # vectors. Qwen's cosine range is materially lower, so applying (for
        # example) the 0.82 floor to it rejects valid image-semantic matches.
        # Keep only the model-agnostic low-confidence checks above.
        return False

    if not _is_text_like_query(query):
        return False

    # OCR-text semantic matches are much noisier than lexical hits. For pure
    # semantic-only queries, be stricter when neither the image leg nor the
    # text-semantic leg is convincingly strong.
    if token_count >= 4 and best_text_sem < 0.93 and best_image_sem < 0.20:
        return True
    if token_count <= 3 and best_text_sem < 0.82 and best_image_sem < 0.14:
        return True

    return False


def _result_from_row(row: Any, media_id: int, score: float) -> SearchResult:
    return SearchResult(
        media_id=media_id, tg_document_id=row["tg_document_id"],
        media_kind=row["media_kind"], sticker_format=row["sticker_format"],
        local_path=row["local_path"], bot_file_id=row["bot_file_id"],
        bot_send_method=row["bot_send_method"],
        bot_cache_status=row["bot_cache_status"],
        set_short_name=row["set_short_name"], set_title=row["set_title"],
        emoji=row["emoji"], is_favorite=bool(row["is_favorite"]),
        is_recent=bool(row["is_recent"]), score=score,
    )


def search_lexical(
    query: str, top_k: int | None = None, *, media_kind: str | None = None,
    active_only: bool = False,
) -> list[SearchResult]:
    """Search OCR and pack text without initializing an image model.

    This is the degraded path for missing/OOM embedding models. It uses the
    existing on-disk FTS indexes and bounded fuzzy OCR scoring.
    """
    if media_kind not in (None, "sticker", "gif"):
        raise ValueError(f"Unsupported media_kind: {media_kind!r}")
    if top_k is None:
        top_k = config.TOP_K
    if top_k <= 0 or not _fts_query_str(query):
        return []

    rows = db.get_conn().execute(
        """SELECT id, tg_document_id, media_kind, sticker_format, local_path,
                  bot_file_id, bot_send_method, bot_cache_status,
                  set_short_name, set_title, emoji, is_installed, is_saved_gif,
                  is_favorite, is_recent, ocr_text
           FROM media_items
           WHERE download_status='ok' OR bot_file_id IS NOT NULL"""
    ).fetchall()
    metadata = {
        row["id"]: row for row in rows
        if media_kind is None or row["media_kind"] == media_kind
        if not active_only or _is_current_media(row)
    }
    eligible = set(metadata)
    if not eligible:
        return []

    ocr_and = _ocr_fts_ranked_ids(query, eligible, operator="AND")
    meta_and = _fts_ranked_ids(query, eligible, operator="AND")
    exact_ocr = set(ocr_and)
    exact_meta = set(meta_and)
    ocr_or = [mid for mid in _ocr_fts_ranked_ids(query, eligible) if mid not in exact_ocr]
    meta_or = [mid for mid in _fts_ranked_ids(query, eligible) if mid not in exact_meta]
    scores = _rrf_fuse_weighted([
        (ocr_and, 2.0), (meta_and, 1.5), (ocr_or, 0.25), (meta_or, 0.15),
    ])
    had_literal_fts = bool(scores)
    for rank, mid in enumerate(
        _ocr_confusable_fts_matches(query, metadata, eligible), start=1,
    ):
        # Literal FTS remains stronger. Only fill gaps from OCR confusables,
        # never promote the new lane above existing exact-text evidence.
        scores.setdefault(mid, 1.0 / (60 + rank))

    for rank, mid in enumerate(
        _ocr_reverse_confusable_matches(query, metadata, eligible), start=1,
    ):
        scores.setdefault(mid, 1.0 / (60 + rank))

    # Do not run O(all OCR text) fuzzy comparisons for ordinary FTS hits.
    # Fuzzy is a tie-breaker among lexical candidates; a full scan is only
    # justified when FTS returned no documents at all.
    fuzzy_ids = scores if had_literal_fts else metadata
    for mid in fuzzy_ids:
        row = metadata[mid]
        text = row["ocr_text"] or ""
        if text:
            fuzzy = ocr_text_match_score(query, text)
            if fuzzy >= 0.55:
                scores[mid] = scores.get(mid, 0.0) + 0.008 * fuzzy

    # Only if normal FTS/fuzzy search found nothing: rescue common two-letter
    # OCR/typing errors in long words. Never let this weaker signal outrank
    # a real lexical hit.
    if not scores:
        from difflib import SequenceMatcher

        query_tokens = [_ocr_stem(t) for t in _ocr_tokens(query) if len(t) >= 6]
        if query_tokens:
            for mid, row in metadata.items():
                text_tokens = [_ocr_stem(t) for t in _ocr_tokens(row["ocr_text"] or "") if len(t) >= 6]
                if not text_tokens:
                    continue
                quality = max(
                    (SequenceMatcher(None, q, t).ratio()
                     for q in query_tokens for t in text_tokens
                     if min(len(q), len(t)) >= 6),
                    default=0.0,
                )
                if quality >= 0.70:
                    scores[mid] = 0.001 * quality

    # Preserve the entire original fuzzy fallback first. A weak, single-word
    # edit rescue only fills remaining gaps when literal FTS found nothing.
    if not had_literal_fts:
        for mid in _ocr_one_edit_fts_matches(query, metadata, eligible):
            scores.setdefault(mid, 0.0065)

    results: list[SearchResult] = []
    pack_count: dict[str, int] = {}
    for mid in sorted(
        scores,
        key=lambda item: (
            _ocr_phrase_bonus(query, _ocr_caption(metadata[item])),
            scores[item],
        ),
        reverse=True,
    ):
        row = metadata[mid]
        key = row["set_short_name"] or f"__single_{mid}"
        if pack_count.get(key, 0) >= 3:
            continue
        pack_count[key] = pack_count.get(key, 0) + 1
        results.append(_result_from_row(row, mid, scores[mid]))
        if len(results) >= top_k:
            break
    return results


def _search_without_image_model(
    query: str, top_k: int, *, media_kind: str | None = None,
    active_only: bool = False,
) -> list[SearchResult]:
    """Use independent Qwen text vectors if present, then OCR-only FTS."""
    if not config.TEXT_EMBED_ENABLED:
        return search_lexical(query, top_k, media_kind=media_kind, active_only=active_only)
    try:
        text_embedder = _get_text_embedder()
        text_cache = _load(text_embedder.model_id())
        if not text_cache.text_media_ids:
            return search_lexical(query, top_k, media_kind=media_kind, active_only=active_only)
        query_vec = text_embedder.embed_text(query, is_query=True)
        if text_cache.text_vecs.shape[1] != len(query_vec):
            raise EmbedError("Text embedding dimension differs from indexed vectors")
        similarities = text_cache.text_vecs @ query_vec
    except (EmbedError, ModelNotInstalled, RuntimeError, ImportError, OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Text embedding unavailable; using FTS: %s", exc)
        return search_lexical(query, top_k, media_kind=media_kind, active_only=active_only)
    ranked_scores = [
        (media_id, float(score))
        for media_id, score in zip(text_cache.text_media_ids, similarities)
        if media_kind is None or (
            media_id in text_cache.meta
            and text_cache.meta[media_id]["media_kind"] == media_kind
        )
        if not active_only or (
            media_id in text_cache.meta
            and _is_current_media(text_cache.meta[media_id])
        )
    ]
    if not ranked_scores or max(score for _, score in ranked_scores) < 0.35:
        return search_lexical(query, top_k, media_kind=media_kind, active_only=active_only)

    ranked = [mid for mid, _ in sorted(ranked_scores, key=lambda pair: pair[1], reverse=True)]
    eligible = set(ranked)
    # Only precise AND lexical evidence boosts Qwen. Weak OR/fuzzy legs
    # distort cross-language paraphrases and are reserved for the FTS fallback.
    ocr_exact = _ocr_fts_ranked_ids(query, eligible, operator="AND")
    pack_exact = _fts_ranked_ids(query, eligible, operator="AND")
    scores = _rrf_fuse_weighted([
        (ranked, 1.0), (ocr_exact, 0.4), (pack_exact, 0.1),
    ])

    results: list[SearchResult] = []
    pack_count: dict[str, int] = {}
    for mid in sorted(
        scores,
        key=lambda item: (
            _ocr_phrase_bonus(query, _ocr_caption(text_cache.meta.get(item))),
            scores[item],
        ),
        reverse=True,
    ):
        row = text_cache.meta.get(mid)
        if row is None:
            continue
        key = row["set_short_name"] or f"__single_{mid}"
        if pack_count.get(key, 0) >= 3:
            continue
        pack_count[key] = pack_count.get(key, 0) + 1
        results.append(_result_from_row(row, mid, scores[mid]))
        if len(results) >= top_k:
            break
    return results


def search(
    query: str, top_k: int | None = None, *, media_kind: str | None = None,
    active_only: bool = False,
) -> list[SearchResult]:
    if media_kind not in (None, "sticker", "gif"):
        raise ValueError(f"Unsupported media_kind: {media_kind!r}")
    if top_k is None:
        top_k = config.TOP_K
    if not query.strip() or top_k <= 0:
        return []

    try:
        embedder = _get_embedder()
        query_vec = embedder.embed_text(query)
    except (EmbedError, ModelNotInstalled, RuntimeError, ImportError, OSError) as exc:
        logging.getLogger(__name__).warning("Image embedding unavailable; using text-only search: %s", exc)
        return _search_without_image_model(query, top_k, media_kind=media_kind, active_only=active_only)

    image_cache = _load(embedder.model_name)
    text_cache = image_cache
    text_query_vec = query_vec
    dedicated_text_active = False
    if config.TEXT_EMBED_ENABLED:
        try:
            text_embedder = _get_text_embedder()
            dedicated_cache = _load(text_embedder.model_id())
            if dedicated_cache is not image_cache and dedicated_cache.text_media_ids:
                dedicated_query = text_embedder.embed_text(query, is_query=True)
                if (
                    dedicated_cache.text_vecs.ndim == 2
                    and dedicated_cache.text_vecs.shape[1] == dedicated_query.shape[0]
                ):
                    text_query_vec = dedicated_query
                    text_cache = dedicated_cache
                    dedicated_text_active = True
        except (EmbedError, ModelNotInstalled, RuntimeError, ImportError, OSError) as exc:
            # The optional text branch must not break image search when its
            # local server cannot start or exits unexpectedly.
            logging.getLogger(__name__).warning(
                "Text embedding unavailable; using image search: %s", exc
            )

    if not image_cache.media_ids and not text_cache.text_media_ids:
        return _search_without_image_model(query, top_k, media_kind=media_kind, active_only=active_only)

    metadata = dict(image_cache.meta)
    metadata.update(text_cache.meta)
    image_best: dict[int, float] = {}
    if image_cache.media_ids:
        image_scores = image_cache.vecs @ query_vec
        for media_id, score in zip(image_cache.media_ids, image_scores.tolist()):
            if media_kind is not None and metadata[media_id]["media_kind"] != media_kind:
                continue
            if active_only and not _is_current_media(metadata[media_id]):
                continue
            if media_id not in image_best or score > image_best[media_id]:
                image_best[media_id] = score

    text_best: dict[int, float] = {}
    if text_cache.text_media_ids:
        text_scores = text_cache.text_vecs @ text_query_vec
        for media_id, score in zip(text_cache.text_media_ids, text_scores.tolist()):
            if media_kind is not None and metadata[media_id]["media_kind"] != media_kind:
                continue
            if active_only and not _is_current_media(metadata[media_id]):
                continue
            if media_id not in text_best or score > text_best[media_id]:
                text_best[media_id] = score

    candidate_ids = set(image_best) | set(text_best)
    if not candidate_ids:
        return search_lexical(query, top_k, media_kind=media_kind, active_only=active_only) if media_kind else []

    vec_ranked = sorted(image_best, key=lambda mid: image_best[mid], reverse=True)
    ocr_sem_ranked = sorted(text_best, key=lambda mid: text_best[mid], reverse=True)
    if (
        dedicated_text_active
        and text_best
        and max(text_best.values()) < _DEDICATED_TEXT_MIN_CONFIDENCE
    ):
        # Image and OCR embeddings answer different kinds of queries. A weak
        # Qwen match otherwise makes generic OCR words (for example, "crying")
        # displace a visually relevant sticker from the top results.
        ocr_sem_ranked = []

    # Multi-word AND FTS is a high-precision signal. Keep OR-only matches as a
    # deliberately weak recall leg: a ubiquitous word must not suppress an
    # otherwise strong visual semantic match.
    fts_ranked = _fts_ranked_ids(query, candidate_ids, operator="AND")
    ocr_ranked = _ocr_fts_ranked_ids(query, candidate_ids, operator="AND")
    fts_ids = set(fts_ranked)
    ocr_ids = set(ocr_ranked)
    fts_or_ranked = [
        media_id
        for media_id in _fts_ranked_ids(query, candidate_ids, operator="OR")
        if media_id not in fts_ids
    ]
    ocr_or_ranked = [
        media_id
        for media_id in _ocr_fts_ranked_ids(query, candidate_ids, operator="OR")
        if media_id not in ocr_ids
    ]

    # FTS is intentionally strict and misses partial/garbled OCR. Keep a
    # bounded fuzzy text leg over the already-loaded metadata instead of
    # letting generic image similarity decide a text query.
    ocr_lexical: dict[int, float] = {}
    for media_id in candidate_ids:
        row = metadata.get(media_id)
        if row is None:
            continue
        try:
            ocr_text = row["ocr_text"] or ""
        except (KeyError, IndexError):
            ocr_text = ""
        if ocr_text:
            score = ocr_text_match_score(query, ocr_text)
            if score >= 0.20:
                ocr_lexical[media_id] = score

    # Old GLM captions can be garbled while a separately stored PP-OCR
    # transcription is legible. Only consult it for a few strong image hits;
    # never promote an OCR-only coincidence or rewrite the production index.
    if (
        embedder.model_name == "google/embeddinggemma-2-gguf"
        and len(query.split()) >= 2
        and _ocr_tokens(query)
        and vec_ranked
        and image_best[vec_ranked[0]] >= 0.70
    ):
        threshold = max(0.69, image_best[vec_ranked[0]] - 0.06)
        shortlist = [
            mid for mid in vec_ranked[:32] if image_best[mid] >= threshold
        ]
        for mid, caption in _shadow_ocr_for_visual_candidates(shortlist).items():
            alternate = ocr_text_match_score(query, caption)
            if alternate >= 0.82 and alternate > ocr_lexical.get(mid, 0.0):
                ocr_lexical[mid] = alternate

    # An OCR word with one internal typo has no FTS posting. Recover it only
    # when *all* literal lexical legs missed, without weakening exact-text or
    # multiword/visual query ranking. The original fuzzy leg remains intact.
    if not (ocr_ranked or ocr_or_ranked or fts_ranked or fts_or_ranked):
        for media_id in _ocr_one_edit_fts_matches(query, metadata, candidate_ids):
            ocr_lexical[media_id] = max(ocr_lexical.get(media_id, 0.0), 0.75)

    fts_w = 2.0 if len(query.split()) <= 3 else 1.0
    text_sem_w = (
        2.0 if dedicated_text_active
        else (1.15 if len(query.split()) >= 2 else 1.0)
    )
    weak_fts_w = 0.15

    semantic_lists: list[tuple[list[int], float]] = []
    if vec_ranked:
        semantic_lists.append((vec_ranked, 1.0))
    if ocr_sem_ranked:
        semantic_lists.append((ocr_sem_ranked, text_sem_w))

    lexical_lists: list[tuple[list[int], float]] = []
    if fts_ranked:
        lexical_lists.append((fts_ranked, fts_w))
    if ocr_ranked:
        lexical_lists.append((ocr_ranked, fts_w))
    if fts_or_ranked:
        lexical_lists.append((fts_or_ranked, weak_fts_w))
    if ocr_or_ranked:
        lexical_lists.append((ocr_or_ranked, weak_fts_w))

    if ocr_lexical:
        # Qwen's dedicated text space is the strongest text signal. Preserve
        # fuzzy OCR as corroboration, but do not let a partial lexical match
        # erase a higher-quality semantic paraphrase/cross-lingual match.
        max_ocr = max(ocr_lexical.values()) or 1.0
        max_img = max(image_best.values()) if image_best else 0.0
        min_img = min(image_best.values()) if image_best else 0.0
        img_span = (max_img - min_img) or 1.0
        max_text = max(text_best.values()) if text_best else 0.0
        min_text = min(text_best.values()) if text_best else 0.0
        text_span = (max_text - min_text) or 1.0
        base_scores = {}
        for media_id in candidate_ids:
            ocr_score = ocr_lexical.get(media_id, 0.0) / max_ocr
            img_score = (image_best.get(media_id, min_img) - min_img) / img_span
            text_score = text_best.get(media_id, -1.0)
            if dedicated_text_active:
                text_score = (text_score - min_text) / text_span
                base_scores[media_id] = 0.60 * text_score + 0.30 * ocr_score + 0.10 * img_score
            else:
                # Calibrated fusion: direct OCR evidence dominates weak visual noise.
                base_scores[media_id] = 0.78 * ocr_score + 0.17 * img_score + 0.05 * max(text_score, 0.0)
    elif lexical_lists:
        rrf = _rrf_fuse_weighted(semantic_lists + lexical_lists)
        vals = list(rrf.values())
        lo, span = min(vals), (max(vals) - min(vals)) or 1.0
        base_scores = {mid: (rrf[mid] - lo) / span for mid in rrf}
    else:
        semantic_base = dict(image_best)
        for media_id, score in text_best.items():
            semantic_base[media_id] = max(score, semantic_base.get(media_id, score))

        ranked_sem = sorted(semantic_base.items(), key=lambda kv: kv[1], reverse=True)
        best_sem = ranked_sem[0][1]
        second_sem = ranked_sem[1][1] if len(ranked_sem) > 1 else -1.0
        best_image_sem = max(image_best.values()) if image_best else -1.0
        best_text_sem = max(text_best.values()) if text_best else -1.0
        if _semantic_only_should_return_empty(
            query,
            best_sem=best_sem,
            second_sem=second_sem,
            best_image_sem=best_image_sem,
            best_text_sem=best_text_sem,
            dedicated_text_active=dedicated_text_active,
        ):
            return []

        # Cosine scores from image and OCR-text embeddings are not calibrated to
        # one another (their ranges differ by an order of magnitude here).
        # Use their ranks for the final fusion instead of ``max(raw_score)``.
        rrf = _rrf_fuse_weighted(semantic_lists)
        vals = list(rrf.values())
        lo, span = min(vals), (max(vals) - min(vals)) or 1.0
        base_scores = {mid: (rrf[mid] - lo) / span for mid in rrf}

    query_lower = query.lower()
    results: list[SearchResult] = []
    for media_id, base in base_scores.items():
        row = metadata.get(media_id)
        if row is None:
            continue
        score = base

        if row["is_favorite"]:
            score += 0.030
        if row["is_recent"]:
            score += 0.015

        emoji = row["emoji"] or ""
        if emoji and emoji in query:
            score += 0.050

        set_title = row["set_title"] or ""
        set_short = row["set_short_name"] or ""
        if query_lower in set_title.lower() or query_lower in set_short.lower():
            score += 0.020

        results.append(
            SearchResult(
                media_id=media_id,
                tg_document_id=row["tg_document_id"],
                media_kind=row["media_kind"],
                sticker_format=row["sticker_format"],
                local_path=row["local_path"],
                bot_file_id=row["bot_file_id"],
                bot_send_method=row["bot_send_method"],
                bot_cache_status=row["bot_cache_status"],
                set_short_name=row["set_short_name"],
                set_title=row["set_title"],
                emoji=emoji or None,
                is_favorite=bool(row["is_favorite"]),
                is_recent=bool(row["is_recent"]),
                score=score,
            )
        )

    # A clearly separated visual winner should not vanish merely because
    # Qwen interprets noisy OCR text differently. This conservative margin
    # applies only to EmbeddingGemma 2 (other model cosine scales differ).
    # Literal OCR phrase matches still take precedence.
    strong_visual_winner: int | None = None
    if (
        dedicated_text_active
        and embedder.model_name == "google/embeddinggemma-2-gguf"
        and len(_ocr_tokens(query)) >= 3
        and len(vec_ranked) >= 2
    ):
        first, second = vec_ranked[:2]
        if image_best[first] >= 0.75 and image_best[first] - image_best[second] >= 0.035:
            strong_visual_winner = first

    # GIF-only visual descriptions are better ranked within the GIF image
    # space than by unrelated OCR-text semantics. Precise FTS evidence and
    # literal OCR phrases retain their priority.
    gif_visual_first = (
        media_kind == "gif"
        and embedder.model_name == "google/embeddinggemma-2-gguf"
        and len(_ocr_tokens(query)) >= 3
        and bool(image_best)
        and not ocr_ranked
        and not fts_ranked
    )
    # The dedicated OCR-text branch can rank unrelated captions above a good
    # visual media match, even when its best cosine is weak. In searches that
    # include stickers, preserve image order when the image signal is strong and
    # neither precise text evidence nor a confident text match is present.
    sticker_visual_first = (
        media_kind in (None, "sticker")
        and embedder.model_name == "google/embeddinggemma-2-gguf"
        and dedicated_text_active
        and len(_ocr_tokens(query)) >= 2
        and bool(image_best)
        and bool(text_best)
        # The previously strict 0.70 floor discarded a visual top-three match
        # at 0.692 even though the best OCR embedding scored below 0.50.
        and max(image_best.values()) >= 0.69
        and max(text_best.values()) < 0.55
        and not ocr_ranked
        and not fts_ranked
    )
    results.sort(
        key=lambda r: (
            _ocr_phrase_bonus(query, _ocr_caption(metadata[r.media_id])),
            r.media_id == strong_visual_winner,
            image_best.get(r.media_id, -1.0) if (gif_visual_first or sticker_visual_first) else r.score,
            r.score,
        ),
        reverse=True,
    )

    set_count: dict[str, int] = {}
    deduped: list[SearchResult] = []
    for r in results:
        key = r.set_short_name or f"__single_{r.media_id}"
        if set_count.get(key, 0) >= 3:
            continue
        set_count[key] = set_count.get(key, 0) + 1
        deduped.append(r)
        if len(deduped) >= top_k:
            break

    return deduped
