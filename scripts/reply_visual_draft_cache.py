"""Offline cache contract for assistant-authored source-image observations.

The records are UNREVIEWED hypotheses. This module neither generates visual
labels nor makes them eligible for production sticker replies. Media paths
are supplied by a trusted caller and never loaded from JSON.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ROLE = re.compile(r"[a-z][a-z_]{1,39}\Z")
_RISK = re.compile(r"[a-z][a-z0-9_]{1,63}\Z")
_FIELDS = frozenset({
    "media_id", "sha256", "role", "counter_queries", "risk_topics",
    "risk_assessed", "confidence", "provenance", "review_status",
    "production_eligible",
})


@dataclass(frozen=True)
class VisualDraft:
    media_id: int
    sha256: str
    role: str
    counter_queries: tuple[str, ...]
    risk_topics: frozenset[str]
    risk_assessed: bool
    confidence: str

    @property
    def production_eligible(self) -> bool:
        return False


def _parse_draft(row: Any) -> VisualDraft:
    if not isinstance(row, dict) or row.keys() != _FIELDS:
        raise ValueError("unknown or missing cache fields")
    media_id = row["media_id"]
    if type(media_id) is not int or media_id < 1:
        raise ValueError("invalid media id")
    if not isinstance(row["sha256"], str) or not _SHA256.fullmatch(row["sha256"]):
        raise ValueError("invalid content digest")
    if not isinstance(row["role"], str) or not _ROLE.fullmatch(row["role"]):
        raise ValueError("invalid source speech act")
    queries = row["counter_queries"]
    if not isinstance(queries, list) or len(queries) > 4 or any(
        not isinstance(q, str) or not q.strip() or len(q) > 240
        for q in queries
    ):
        raise ValueError("invalid counter utterance queries")
    risks = row["risk_topics"]
    if not isinstance(risks, list) or len(risks) > 10 or any(
        not isinstance(r, str) or not _RISK.fullmatch(r) for r in risks
    ):
        raise ValueError("invalid visual risk labels")
    if type(row["risk_assessed"]) is not bool:
        raise ValueError("risk assessment status must be boolean")
    if row["confidence"] not in ("high", "medium", "low"):
        raise ValueError("invalid visual confidence")
    if (row["provenance"] != "assistant_visual_draft"
            or row["review_status"] != "unreviewed"
            or row["production_eligible"] is not False):
        raise ValueError("unapproved cache cannot self-certify production use")
    return VisualDraft(
        media_id=media_id,
        sha256=row["sha256"],
        role=row["role"],
        counter_queries=tuple(q.strip() for q in queries),
        risk_topics=frozenset(risks),
        risk_assessed=row["risk_assessed"],
        confidence=row["confidence"],
    )


def load_visual_drafts(document: Any) -> dict[int, VisualDraft]:
    """Validate parsed JSON without silently overriding duplicate records."""
    if not isinstance(document, dict) or document.keys() != {"schema_version", "entries"}:
        raise ValueError("invalid visual cache document")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported visual cache version")
    entries = document["entries"]
    if not isinstance(entries, list) or len(entries) > 100_000:
        raise ValueError("invalid visual cache entry list")
    parsed: dict[int, VisualDraft] = {}
    for row in entries:
        item = _parse_draft(row)
        if item.media_id in parsed:
            raise ValueError(f"duplicate media id: {item.media_id}")
        parsed[item.media_id] = item
    return parsed


@dataclass(frozen=True)
class CacheDecision:
    role: object | None
    risk_topics: frozenset[str] | None
    reason: str

    @property
    def production_eligible(self) -> bool:
        return False


def sha256_source(path: Any) -> str | None:
    """Hash the requested original in bounded chunks, never modify it."""
    import hashlib
    from pathlib import Path

    try:
        p = Path(path)
        if not p.is_file():
            return None
        hash_state = hashlib.sha256()
        with p.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                hash_state.update(block)
        return hash_state.hexdigest()
    except (OSError, ValueError, TypeError):
        return None


def offline_visual_context(
    cache: dict[int, VisualDraft],
    media_id: int,
    original_path: Any,
    *,
    allow_assistant_drafts: bool = False,
) -> CacheDecision:
    """Reject stale/uncertain/unreviewed content unless expressly offline.

    Even with explicit offline opt-in this returns only a hypothesis; caller
    must never interpret it as recipient consent or production approval.
    """
    from scripts.reply_auto_role import StickerRole

    if allow_assistant_drafts is not True:
        return CacheDecision(None, None, "disabled_by_default")
    item = cache.get(media_id)
    if item is None:
        return CacheDecision(None, None, "missing_annotation")
    digest = sha256_source(original_path)
    if digest is None:
        return CacheDecision(None, None, "missing_file")
    if digest != item.sha256:
        return CacheDecision(None, None, "stale_file")
    if not item.risk_assessed:
        return CacheDecision(None, None, "unassessed_visual_risks")
    if item.risk_topics:
        return CacheDecision(None, item.risk_topics, "unresolved_visual_risks")
    if item.confidence == "low":
        return CacheDecision(None, frozenset(), "low_visual_confidence")
    if item.role == "unknown" or not item.counter_queries:
        return CacheDecision(None, frozenset(), "unresolved_visual_meaning")
    return CacheDecision(
        StickerRole(item.role, item.counter_queries, "assistant_visual_cache_unreviewed"),
        frozenset(),
        "unreviewed_offline_only",
    )


def sources_requiring_refresh(
    cache: dict[int, VisualDraft],
    candidates: list[tuple[int, Any]],
) -> tuple[int, ...]:
    """Inspect ONLY provided new/changed source IDs, not the whole collection."""
    pending = []
    observed = set()
    for media_id, path in candidates:
        if type(media_id) is not int or media_id < 1 or media_id in observed:
            raise ValueError("invalid or repeated source id")
        observed.add(media_id)
        item = cache.get(media_id)
        if item is None or sha256_source(path) != item.sha256:
            pending.append(media_id)
    return tuple(pending)
