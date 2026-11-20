"""Two-sided reply-move evidence is a preview, never an auto-send decision."""
import pytest

from scripts.reply_move_pairing import preview_reply_moves


def candidate(mid, kind, move, *, risks=(), confidence="high", reviewed=False):
    return {
        "media_id": mid,
        "relation_type": kind,
        "reply_move": move,
        "risk_topics": list(risks),
        "confidence": confidence,
        "human_reviewed": reviewed,
        "production_eligible": False,
        "hypothetical_source_trigger": "example only",
    }


DRAFTS = (
    candidate(2889, "conditional_reply", "goodnight_wish"),
    candidate(34285, "conditional_reply", "affectionate_acknowledgment", confidence="medium"),
    candidate(33873, "conditional_reply", "goodwill_wish"),
    candidate(1508, "conditional_reply", "sarcastic_posts_jab", risks=("family_conflict",)),
    candidate(329, "standalone", "dark_fatalism_quote", risks=("death",)),
    candidate(794, "emotion_only", "awkward_blank_stare"),
)


def preview(ocr, *, source_id=56855, risks=frozenset(), evidence="assistant_visual_audit",
            drafts=DRAFTS):
    return preview_reply_moves(
        source_id, ocr, drafts,
        source_risk_topics=risks,
        source_evidence=evidence,
    )


def test_reciprocal_goodnight_is_explicit_only():
    p = preview("Спокойной ночи!")
    assert p.source_act == "goodnight"
    assert [x.media_id for x in p.candidates] == [2889]
    assert p.candidates[0].relation == "explicit_reciprocal_wish"
    assert p.production_eligible is False


@pytest.mark.parametrize("text", ["спасибо", "Спасибо за пиво", "Спасибо за помощь!"])
def test_gratitude_affection_is_contextual_not_validated(text):
    p = preview(text, source_id=4370)
    assert [x.media_id for x in p.candidates] == [34285]
    assert p.candidates[0].relation == "context_dependent_affection"
    assert p.candidates[0].human_relevance_graded is False


@pytest.mark.parametrize("text", [
    "Умер друг, спокойной ночи",
    "Не желаю спокойной ночи",
    "Спокойной ночи?",
    "Спасибо?",
    "Спокойной ночи?!",
    "Спокойной ночи, я умру",
    "Спасибо за плохие новости и смерть",
    "в чём смысл этой жизни?",
    "привет",
    "",
    "спокойной ночи! спасибо",
])
def test_unknown_or_mixed_contexts_abstain(text):
    p = preview(text)
    assert p.candidates == ()
    assert p.production_eligible is False


def test_missing_source_risk_assessment_abstains():
    assert preview("спокойной ночи", risks=None).reason == "unassessed_source_risk"
    assert preview("спокойной ночи", risks=frozenset({"risk_unknown"})).reason == "source_risk"


def test_automatic_ocr_without_visual_audit_abstains():
    p = preview("спокойной ночи", evidence="unknown")
    assert p.candidates == ()
    assert p.reason == "unverified_source"
    assert preview("спокойной ночи", evidence="bot_ocr").candidates == ()


def test_no_send_for_standalone_emotions_and_risky_reply():
    p = preview("спокойной ночи", drafts=(
        candidate(123, "emotion_only", "goodnight_wish"),
        candidate(124, "standalone", "goodnight_wish"),
        candidate(125, "conditional_reply", "goodnight_wish", risks=("death",)),
        candidate(126, "conditional_reply", "goodnight_wish", reviewed=True),
        candidate(127, "conditional_reply", "goodnight_wish", confidence="low"),
    ))
    assert p.candidates == ()


def test_source_not_echoed_as_reply_and_no_duplicate_ids():
    p = preview("спокойной ночи",source_id=2889, drafts=(
        candidate(2889, "conditional_reply", "goodnight_wish"),
        candidate(111, "conditional_reply", "goodnight_wish"),
        candidate(111, "conditional_reply", "goodnight_wish"),
    ))
    assert [x.media_id for x in p.candidates] == [111]


def test_malformed_candidate_metadata_fails_closed():
    bad = (candidate(123,"conditional_reply","goodnight_wish"),
           {"media_id":444,"relation_type":"conditional_reply","reply_move":"goodnight_wish"},
           candidate(0,"conditional_reply","goodnight_wish"),
           candidate(456,"conditional_reply","goodnight_wish",risks=("unknown",)),
           {**candidate(500,"conditional_reply","goodnight_wish"),"risk_topics":None},
           {**candidate(502,"conditional_reply","goodnight_wish"),"production_eligible":True})
    p = preview("спокойной ночи",drafts=bad)
    assert [x.media_id for x in p.candidates] == [123]


def test_invalid_source_id_and_annotation_collection_rejected():
    with pytest.raises(ValueError):
        preview("спокойной ночи",source_id=True)
    with pytest.raises(ValueError):
        preview("спокойной ночи",source_id=-5)
    with pytest.raises(ValueError):
        preview("спокойной ночи",drafts="not-an-annotation-list")
