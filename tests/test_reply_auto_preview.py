"""Auto-generated conversational-role previews never imply human approval."""

from scripts.reply_auto_preview import suggest_draft_reactions


def item(mid: int, when: str, *, pack=None, avoid=None):
    return {
        "media_id": mid, "use_when": [when],
        "tags": [when.split()[-1]],
        "description": when, "text": None, "avoid_when": avoid or [],
        "human_reviewed": False, "production_eligible": False,
        "pack": pack,
    }


def score(tokens, entry):
    return float(len(set(tokens) & set(" ".join(entry["use_when"]).split())))


def test_auto_hello_uses_reply_context_instead_of_random_item():
    entries = [
        item(1, "ответить на приветствие друга"),
        item(2, "взрослые обмениваются абсурдными пошлыми шутками"),
        item(3, "в шутку возразить грубому подколу друга"),
    ]
    result = suggest_draft_reactions("привет дружище", entries, score)
    assert result.role == "greeting"
    assert result.media_ids[0] == 1
    assert result.reason == "offline_preview_only"


def test_no_confident_sticker_role_means_no_candidates():
    entries = [item(1, "ответить на приветствие друга")]
    for text in ("", "plusgolos ru plusgolos ru", "котенок действительно умер"):
        result = suggest_draft_reactions(text, entries, score)
        assert result.media_ids == ()
        assert result.reason != "offline_preview_only"


def test_response_diversity_does_not_repeat_same_pack():
    entries = [
        item(1, "в ответ пожелать спокойной ночи", pack="a"),
        item(2, "другу ответить спокойной ночи", pack="a"),
        item(3, "пожелать другу сладких снов", pack="b"),
    ]
    result = suggest_draft_reactions(
        "спокойной ночи", entries, score, limit=3,
    )
    assert len(result.media_ids) == 2
    assert len(set(result.media_ids)) == 2


def test_cannot_infer_real_world_safety_or_approval_from_ocr():
    entries = [item(1, "в ответ пожелать спокойной ночи")]
    result = suggest_draft_reactions("спокойной ночи", entries, score)
    assert result.media_ids
    assert result.reason == "offline_preview_only"
    assert not entries[0]["human_reviewed"]
    assert not entries[0]["production_eligible"]


def test_avoid_when_veto_can_exclude_candidate():
    entries = [
        item(1, "ответить на приветствие друга",
             avoid=["привет дружище"]),
        item(2, "весело поздороваться в чате"),
    ]
    result = suggest_draft_reactions("привет дружище", entries, score)
    assert 1 not in result.media_ids
