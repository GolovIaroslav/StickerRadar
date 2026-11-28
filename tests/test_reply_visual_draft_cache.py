"""Tests for a strictly offline, content-bound source-vision annotation cache."""
from __future__ import annotations

import hashlib
import json

import pytest

from scripts.reply_visual_draft_cache import load_visual_drafts


def record(media_id: int, raw: bytes) -> dict:
    return {
        "media_id": media_id,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "role": "greeting",
        "counter_queries": ["ответить на приветствие друга"],
        "risk_topics": [],
        "risk_assessed": True,
        "confidence": "high",
        "provenance": "assistant_visual_draft",
        "review_status": "unreviewed",
        "production_eligible": False,
    }


def document(*entries: dict) -> dict:
    return {"schema_version": 1, "entries": list(entries)}


def test_load_visual_draft_strictly_checks_input():
    raw = b"example"
    entries = load_visual_drafts(document(record(4, raw)))
    entry = entries[4]
    assert entry.media_id == 4
    assert entry.sha256 == hashlib.sha256(raw).hexdigest()
    assert entry.role == "greeting"
    assert entry.counter_queries == ("ответить на приветствие друга",)
    assert entry.risk_topics == frozenset()
    assert not entry.production_eligible


@pytest.mark.parametrize("change", [
    {"media_id": -1},
    {"media_id": True},
    {"sha256": "bad-hash"},
    {"role": ""},
    {"counter_queries": "not a list"},
    {"counter_queries": [""]},
    {"risk_topics": [""]},
    {"risk_assessed": "false"},
    {"confidence": "certain"},
    {"provenance": "llm_verified"},
    {"review_status": "human_reviewed"},
    {"production_eligible": True},
])
def test_rejects_malformed_or_self_approved_data(change):
    e = record(4, b"file")
    e.update(change)
    with pytest.raises(ValueError):
        load_visual_drafts(document(e))


def test_duplicate_entries_cannot_replace_evidence_silently():
    e = record(12, b"one")
    with pytest.raises(ValueError):
        load_visual_drafts(document(e, {**e, "sha256": "a" * 64}))


def test_unversioned_or_foreign_schema_rejected():
    e = record(1, b"file")
    for raw in ({"entries": [e]}, {"schema_version": 2, "entries": [e]},
                {"schema_version": True, "entries": [e]}):
        with pytest.raises(ValueError):
            load_visual_drafts(raw)


def test_cache_serialization_is_not_needed_for_loader():
    # The validator takes a parsed document, not an untrusted filesystem path.
    raw = json.loads(json.dumps(document(record(7, b"file"))))
    assert list(load_visual_drafts(raw)) == [7]


def test_content_bound_draft_is_only_usable_offline(tmp_path):
    from scripts.reply_visual_draft_cache import offline_visual_context

    image = tmp_path / "sticker.webp"
    image.write_bytes(b"same-content")
    cache = load_visual_drafts(document(record(4, b"same-content")))
    assert offline_visual_context(cache, 4, image).reason == "disabled_by_default"
    context = offline_visual_context(cache, 4, image, allow_assistant_drafts=True)
    assert context.reason == "unreviewed_offline_only"
    assert context.role.role == "greeting"
    assert context.role.counter_queries == ("ответить на приветствие друга",)
    assert context.risk_topics == frozenset()
    assert not context.production_eligible


def test_modified_or_missing_image_never_reuses_stale_semantics(tmp_path):
    from scripts.reply_visual_draft_cache import offline_visual_context

    path = tmp_path / "source.webp"
    path.write_bytes(b"older")
    cache = load_visual_drafts(document(record(5, b"older")))
    path.write_bytes(b"newer")
    assert offline_visual_context(cache, 5, path, allow_assistant_drafts=True).reason == "stale_file"
    path.unlink()
    assert offline_visual_context(cache, 5, path, allow_assistant_drafts=True).reason == "missing_file"


@pytest.mark.parametrize("change,expected_reason", [
    ({"risk_assessed": False}, "unassessed_visual_risks"),
    ({"risk_topics": ["possible_real_world_distress"]}, "unresolved_visual_risks"),
    ({"confidence": "low"}, "low_visual_confidence"),
    ({"role": "unknown", "counter_queries": []}, "unresolved_visual_meaning"),
    ({"counter_queries": []}, "unresolved_visual_meaning"),
])
def test_unapproved_or_uncertain_visual_draft_abstains(tmp_path, change, expected_reason):
    from scripts.reply_visual_draft_cache import offline_visual_context

    path = tmp_path / "source.webp"
    path.write_bytes(b"image")
    data = record(8, b"image")
    data.update(change)
    cache = load_visual_drafts(document(data))
    decision = offline_visual_context(cache, 8, path, allow_assistant_drafts=True)
    assert decision.reason == expected_reason
    assert decision.role is None


def test_refresh_queue_contains_only_unseen_and_changed_source_files(tmp_path):
    from scripts.reply_visual_draft_cache import sources_requiring_refresh

    original = tmp_path / "one.webp"
    updated = tmp_path / "two.webp"
    newly_seen = tmp_path / "three.webp"
    for p, content in [(original, b"a"), (updated, b"updated"), (newly_seen, b"three")]:
        p.write_bytes(content)
    cache = load_visual_drafts(document(record(1, b"a"), record(2, b"old")))
    pending = sources_requiring_refresh(
        cache, [(1, original), (2, updated), (3, newly_seen)],
    )
    assert pending == (2, 3)
    assert updated.read_bytes() == b"updated"
    assert newly_seen.read_bytes() == b"three"


def test_unknown_source_is_not_trusted_even_if_path_is_valid(tmp_path):
    from scripts.reply_visual_draft_cache import offline_visual_context

    path = tmp_path / "file.webp"
    path.write_bytes(b"image")
    assert offline_visual_context({}, 10, path, allow_assistant_drafts=True).reason == "missing_annotation"


def test_content_addressed_draft_can_feed_offline_preview_but_not_production(tmp_path):
    from scripts.reply_auto_preview import suggest_draft_reactions
    from scripts.reply_visual_draft_cache import offline_visual_context

    source = tmp_path / "one.webp"
    source.write_bytes(b"hello-visual")
    cache = load_visual_drafts(document(record(3, b"hello-visual")))
    context = offline_visual_context(cache, 3, source, allow_assistant_drafts=True)
    assert context.role is not None
    candidate = {
        "media_id": 25,
        "description": "дружелюбное приветствие",
        "use_when": ["ответить на приветствие друга"],
        "tags": ["привет"],
        "text": None,
        "avoid_when": [],
        "pack": "test",
        "human_reviewed": False,
        "production_eligible": False,
    }

    def lexical_score(tokens, entry):
        return float(bool(tokens) and "приветствие" in entry["use_when"][0])

    reply = suggest_draft_reactions(
        "", [candidate], lexical_score,
        visual_role=context.role, visual_risk_topics=context.risk_topics,
    )
    assert reply.media_ids == (25,)
    assert reply.reason == "offline_preview_only"
    assert not context.production_eligible
    assert not candidate["production_eligible"]
