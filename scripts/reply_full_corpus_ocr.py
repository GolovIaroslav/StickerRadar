"""Offline OCR-only longlist retrieval over the EXISTING StickerRadar FTS5.

A textual hit is not proof of conversational appropriateness, visual safety,
or recipient consent. This never approves auto-send, and requires SQLite
query_only=ON. No schema or index creation on the production database.
"""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Collection

_STOP = frozenset({
    "ответить", "весело", "шуткой", "шутку", "собеседник", "другу",
    "друга", "друзья", "когда", "можно", "чтобы", "хочется",
    "после", "очень", "этого", "самого", "дружеской", "разговор",
    "стикер", "кандидат", "реакцию", "реакцией",
})


def _fts_request(text: str) -> str | None:
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    terms = []
    for word in words:
        if not word.isalpha() or len(word) < 4 or word in _STOP:
            continue
        # Prefixes tolerate common OCR endings without relaxing to 2-letter
        # fragments that flood a 6500-media collection.
        prefix = word[:5] if len(word) >= 6 else word[:4]
        if prefix not in terms:
            terms.append(prefix)
        if len(terms) >= 8:
            break
    return " OR ".join(f'"{term}"*' for term in terms) if terms else None


def discover_ocr_candidates(
    conn: sqlite3.Connection,
    queries: tuple[str, ...],
    *,
    exclude_ids: Collection[int] = frozenset(),
    limit: int = 20,
    pack_cap: int = 3,
) -> tuple[int, ...]:
    """Read-only, bounded OCR candidate retrieval; no suitability claim."""
    if (
        not isinstance(queries, tuple) or not 1 <= len(queries) <= 4
        or any(not isinstance(q, str) or len(q) > 350 for q in queries)
        or type(limit) is not int or not 1 <= limit <= 100
        or type(pack_cap) is not int or not 1 <= pack_cap <= 20
        or any(type(mid) is not int or mid < 1 for mid in exclude_ids)
    ):
        raise ValueError("invalid offline retrieval inputs")
    if conn.execute("PRAGMA query_only").fetchone()[0] != 1:
        raise ValueError("read-only SQLite connection required")

    skip = tuple(sorted(set(exclude_ids)))
    excluded_sql = f" AND m.id NOT IN ({','.join('?' for _ in skip)})" if skip else ""
    sql = (
        "SELECT m.id, m.set_short_name, bm25(media_ocr_fts) "
        "FROM media_ocr_fts JOIN media_items m ON m.id=media_ocr_fts.rowid "
        "WHERE media_ocr_fts MATCH ? AND m.media_kind='sticker' "
        "AND m.download_status='ok' "
        "AND (m.is_installed=1 OR m.is_favorite=1 OR m.is_recent=1) "
        "AND length(trim(coalesce(m.ocr_text,'')))>=3"
        + excluded_sql + " ORDER BY bm25(media_ocr_fts) LIMIT 256"
    )
    scores: dict[int, float] = defaultdict(float)
    packs: dict[int, str] = {}
    for query in queries:
        fts = _fts_request(query)
        if not fts:
            continue
        try:
            matches = conn.execute(sql, (fts, *skip)).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError("OCR FTS schema unavailable") from exc
        for rank, (mid, pack, _bm25) in enumerate(matches):
            scores[int(mid)] += 1.0 / (10 + rank)
            packs[int(mid)] = str(pack) if pack else f"__single_{mid}"
    ordered = sorted(scores, key=lambda mid: (-scores[mid], mid))
    counts: dict[str, int] = defaultdict(int)
    selected = []
    for mid in ordered:
        pack = packs[mid]
        if counts[pack] >= pack_cap:
            continue
        counts[pack] += 1
        selected.append(mid)
        if len(selected) >= limit:
            break
    return tuple(selected)
