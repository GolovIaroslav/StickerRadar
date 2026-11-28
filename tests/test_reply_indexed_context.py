"""An inbound file can reuse a content-bound source note, never approve sends."""
import hashlib
import sqlite3

import pytest

from scripts.reply_indexed_context import prepare_offline_indexed_context
from scripts.reply_message_evidence import MessageEvidence
from scripts.reply_visual_draft_cache import load_visual_drafts


def evidence(text=None):
    return MessageEvidence(
        media_location="replied_to", media_caption=None,
        owner_text=text, reply_parent_text=None, is_forwarded=True,
    )


def note(mid, content=b"sticker", **overrides):
    entry = {
        "media_id": mid, "sha256": hashlib.sha256(content).hexdigest(),
        "role": "greeting", "counter_queries": ["ответить приветствием"],
        "risk_topics": [], "risk_assessed": True, "confidence": "high",
        "provenance": "assistant_visual_draft", "review_status": "unreviewed",
        "production_eligible": False,
    }
    entry.update(overrides)
    return entry


def cache(*items):
    return load_visual_drafts({"schema_version": 1, "entries": list(items)})


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    conn.execute("""CREATE TABLE media_items (
        id INTEGER PRIMARY KEY, sha256 TEXT, local_path TEXT,
        media_kind TEXT, download_status TEXT,
        is_installed INTEGER, is_favorite INTEGER, is_recent INTEGER)""")
    yield conn
    conn.close()


def insert(conn, mid, path, data=b"sticker", *,
           kind="sticker", status="ok", active=True):
    conn.execute(
        "INSERT INTO media_items VALUES (?,?,?,?,?,?,?,?)",
        (mid, hashlib.sha256(data).hexdigest(), str(path), kind, status,
         int(active), 0, 0),
    )


def call(db, incoming, drafts, *, owner_text=None, optin=True):
    return prepare_offline_indexed_context(
        db, incoming, drafts, evidence(owner_text),
        allow_assistant_drafts=optin,
    )


def test_valid_file_reuses_visual_note_but_never_authenticates_chat(tmp_path, db):
    source = tmp_path / "source.webp"
    inbound = tmp_path / "incoming.webp"
    source.write_bytes(b"sticker")
    inbound.write_bytes(b"sticker")
    insert(db, 111, source)
    db.execute("PRAGMA query_only=ON")
    context = call(db, inbound, cache(note(111)), owner_text="подбери ответ")
    assert context.source_id == 111
    assert context.visual.role.role == "greeting"
    assert context.visual.reason == "unreviewed_offline_only"
    assert context.message.owner_text == "подбери ответ"
    assert context.message.has_chat_history is False
    assert context.message.risk_assessed is False
    assert context.production_eligible is False


def test_disabled_by_default_even_when_cached(tmp_path, db):
    source = tmp_path / "known.webp"
    source.write_bytes(b"sticker")
    insert(db, 111, source)
    db.execute("PRAGMA query_only=ON")
    context = call(db, source, cache(note(111)), optin=False)
    assert context.source_id is None
    assert context.visual.role is None
    assert context.reason == "disabled_by_default"


@pytest.mark.parametrize("changed", ["inbound", "original", "db_digest", "db_status", "db_kind", "db_inactive"])
def test_stale_or_ineligible_source_abstains(tmp_path, db, changed):
    original = tmp_path / "one.webp"
    incoming = tmp_path / "new.webp"
    original.write_bytes(b"sticker")
    incoming.write_bytes(b"sticker")
    insert(db, 111, original)
    if changed == "inbound":
        incoming.write_bytes(b"different")
    elif changed == "original":
        original.write_bytes(b"different")
    elif changed == "db_digest":
        db.execute("UPDATE media_items SET sha256=? WHERE id=111", ("b" * 64,))
    elif changed == "db_status":
        db.execute("UPDATE media_items SET download_status='failed' WHERE id=111")
    elif changed == "db_kind":
        db.execute("UPDATE media_items SET media_kind='gif' WHERE id=111")
    else:
        db.execute("UPDATE media_items SET is_installed=0 WHERE id=111")
    db.execute("PRAGMA query_only=ON")
    result = call(db, incoming, cache(note(111)))
    assert result.visual.role is None
    assert result.production_eligible is False


def test_ambiguous_hash_annotations_fail_closed(tmp_path, db):
    incoming = tmp_path / "same.webp"
    incoming.write_bytes(b"sticker")
    db.execute("PRAGMA query_only=ON")
    result = call(db, incoming, cache(note(111), note(222)))
    assert result.reason == "ambiguous_cached_hash"
    assert result.source_id is None


def test_source_without_cached_annotation_never_queries_unknown_media(tmp_path, db):
    incoming = tmp_path / "unseen.webp"
    incoming.write_bytes(b"other")
    db.execute("PRAGMA query_only=ON")
    result = call(db, incoming, cache(note(111)))
    assert result.reason == "no_matching_cached_source"
    assert result.source_id is None


def test_untrusted_visual_cache_or_real_world_context_never_enables_send(tmp_path, db):
    incoming = tmp_path / "source.webp"
    incoming.write_bytes(b"sticker")
    insert(db, 111, incoming)
    db.execute("PRAGMA query_only=ON")
    result = call(db, incoming, cache(note(111, risk_topics=["unresolved"])),
                  owner_text="неуместный подкол в серьёзном разговоре")
    assert result.visual.role is None
    assert result.visual.reason == "unresolved_visual_risks"
    assert result.message.owner_text is not None
    assert result.message.tone_known is False
    assert result.production_eligible is False


def test_read_only_sqlite_required(tmp_path, db):
    incoming = tmp_path / "source.webp"
    incoming.write_bytes(b"sticker")
    insert(db, 111, incoming)
    with pytest.raises(ValueError, match="read-only"):
        call(db, incoming, cache(note(111)))


def test_invalid_evidence_type_rejected(tmp_path, db):
    incoming = tmp_path / "source.webp"
    incoming.write_bytes(b"sticker")
    db.execute("PRAGMA query_only=ON")
    with pytest.raises(ValueError, match="message evidence"):
        prepare_offline_indexed_context(
            db, incoming, {}, {"text": "not verified"},
            allow_assistant_drafts=True,
        )



@pytest.mark.parametrize("claim", ["has_chat_history", "tone_known", "risk_assessed"])
def test_invented_chat_safety_claims_are_rejected(tmp_path, db, claim):
    incoming = tmp_path / "source.webp"
    incoming.write_bytes(b"sticker")
    insert(db, 111, incoming)
    db.execute("PRAGMA query_only=ON")
    forged = {**evidence().__dict__, claim: True}
    result = prepare_offline_indexed_context(
        db, incoming, cache(note(111)),
        MessageEvidence(**forged), allow_assistant_drafts=True,
    )
    assert result.reason == "unsupported_chat_assessment"
    assert result.visual.role is None
    assert result.production_eligible is False


def test_missing_inbound_file_refuses_to_reuse_annotation(tmp_path, db):
    db.execute("PRAGMA query_only=ON")
    result = call(db, tmp_path / "never-downloaded.webp", cache(note(111)))
    assert result.reason == "unreadable_inbound_file"
    assert result.source_id is None


def test_unvalidated_cache_cannot_override_selected_source(tmp_path, db):
    db.execute("PRAGMA query_only=ON")
    with pytest.raises(ValueError, match="invalid cached"):
        call(db, tmp_path / "input.webp", {111: {"sha256": "f" * 64}})
