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


def test_emoji_fallback_only_on_unknown_ocr():
    entries = [
        item(1, "ответить на дружелюбную улыбку милой реакцией"),
        item(2, "в ответ пожелать спокойной ночи"),
    ]
    unknown = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", entries, score, source_emoji="😊"
    )
    assert unknown.role == "friendly"
    assert 1 in unknown.media_ids

    explicit = suggest_draft_reactions(
        "спокойной ночи", entries, score, source_emoji="😊"
    )
    assert explicit.role == "goodnight"
    assert explicit.media_ids[0] == 2


def test_emoji_fallback_does_not_guess_from_animal_or_alarm():
    entries = [item(1, "весело поддержать смешное восклицание")]
    for emoji in ("🐱", "🦊", "🚨", "🆘", "🌟"):
        result = suggest_draft_reactions(
            "plusgolos ru plusgolos ru", entries, score, source_emoji=emoji
        )
        assert result.media_ids == ()


def test_sensitive_ocr_blocks_emoji_fallback_regardless_of_emoji():
    entries = [item(1, "ответить на дружелюбную улыбку милой реакцией")]
    result = suggest_draft_reactions(
        "котенок действительно умер", entries, score, source_emoji="😊"
    )
    assert result.media_ids == ()
    assert result.reason == "ambiguous_serious_topic"


def test_emoji_only_context_does_not_enable_sexual_or_dark_replies():
    safe = item(1, "подколоть нелепую ошибку")
    sexual = item(2, "подколоть нелепую ошибку")
    sexual["text"] = "я знаю что ты дрочишь"
    sexual["humor_mechanisms"] = ["sexual-innuendo"]
    dark = item(3, "подколоть нелепую ошибку")
    dark["text"] = "котенок умер"
    dark["humor_mechanisms"] = ["gallows-humor"]

    result = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", [sexual, dark, safe], score,
        source_emoji="🤡", limit=3,
    )
    assert result.role == "self_mockery"
    assert result.media_ids == (1,)


def test_textual_source_does_not_auto_enable_explicit_memes():
    sexual = item(2, "взрослые обмениваются абсурдными пошлыми шутками")
    sexual["humor_mechanisms"] = ["sexual-innuendo"]
    sexual["text"] = "секс"
    result = suggest_draft_reactions(
        "лиса с пиздой", [sexual], score, source_emoji="🦊"
    )
    assert result.media_ids == ()


def test_readable_unclassified_russian_ocr_blocks_emoji_guess():
    entries = [
        item(1, "ответить на дружелюбную улыбку милой реакцией"),
        item(2, "подколоть нелепую ошибку"),
    ]
    for words, emoji in (
        ("алло да я на месте", "😊"),
        ("ты кажется уронил", "🤡"),
        ("выебал кабан bac", "✅"),
        ("0 быть п добру v 0", "❤️"),
    ):
        result = suggest_draft_reactions(words, entries, score, source_emoji=emoji)
        assert result.media_ids == ()
        assert result.reason == "readable_ocr_unclassified"


def test_unclassified_english_phrase_does_not_inherit_emoji_meaning():
    entries = [item(1, "весело порадоваться вместе с другом")]
    result = suggest_draft_reactions(
        "my friend is not here", entries, score, source_emoji="😊"
    )
    assert result.media_ids == ()
    assert result.reason == "readable_ocr_unclassified"


def test_likely_garbled_ocr_still_allows_emoji_hint():
    entries = [item(1, "ответить на дружелюбную улыбку милой реакцией")]
    result = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", entries, score, source_emoji="😊"
    )
    assert result.role == "friendly"
    assert result.media_ids == (1,)
