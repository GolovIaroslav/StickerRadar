"""Auto-generated conversational-role previews never imply human approval."""

from scripts.reply_auto_preview import suggest_draft_reactions
from scripts.reply_auto_role import StickerRole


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


def test_visual_hint_only_used_for_unreadable_ocr():
    entries = [
        item(1, "ответить на дружелюбную улыбку милой реакцией"),
        item(2, "в ответ пожелать спокойной ночи"),
    ]
    unknown = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", entries, score, source_emoji="😊",
        visual_role=StickerRole("friendly", ("ответить на дружелюбную улыбку милой реакцией",)),
        visual_risk_topics=frozenset(),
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


def test_visual_context_does_not_enable_sexual_or_dark_replies():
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
        visual_role=StickerRole("self_mockery", ("подколоть нелепую ошибку",)),
        visual_risk_topics=frozenset(),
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


def test_likely_garbled_ocr_requires_visual_hint():
    entries = [item(1, "ответить на дружелюбную улыбку милой реакцией")]
    result = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", entries, score, source_emoji="😊",
        visual_role=StickerRole("friendly", ("ответить на дружелюбную улыбку милой реакцией",)),
        visual_risk_topics=frozenset(),
    )
    assert result.role == "friendly"
    assert result.media_ids == (1,)


def test_role_filter_excludes_unrelated_food_and_refusal_replies():
    rabbit = item(1, "ответить милым смущением на комплимент")
    food = item(2, "пошутить что снова хочется есть")
    refusal = item(3, "мягко отвергнуть нелепое предложение друга")
    result = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", [food, refusal, rabbit], score,
        source_emoji="😊",
        visual_role=StickerRole("friendly", ("ответить милым смущением на комплимент",)),
        visual_risk_topics=frozenset(),
    )
    assert result.role == "friendly"
    assert result.media_ids == (1,)


def test_goodnight_does_not_match_snova_eating():
    bedtime = item(1, "пожелать другу спокойной ночи")
    hungry = item(2, "пошутить что снова хочется есть")
    result = suggest_draft_reactions(
        "Спокойной ночи!", [hungry, bedtime], score,
    )
    assert result.media_ids == (1,)


def test_insult_preview_requires_a_counter_reaction():
    sarcastic = item(1, "в шутку возразить грубому подколу")
    gloomy = item(2, "саркастично пожаловаться на тяжёлый будний день")
    romantic = item(3, "ответить милым смущением на комплимент")
    result = suggest_draft_reactions(
        "дрочишь гнида", [gloomy, romantic, sarcastic], score,
    )
    assert result.role == "insult"
    assert result.media_ids == (1,)


def test_known_label_requires_specific_reply_usage():
    label = item(1, "друг навешивает на тебя нелепый ярлык")
    generic_agreement = item(2, "согласиться с шуткой друга")
    result = suggest_draft_reactions(
        "ваши сыновья становятся фембоями", [generic_agreement, label], score,
    )
    assert result.role == "label"
    assert result.media_ids == (1,)


def test_clear_role_without_specific_candidate_abstains():
    irrelevant = item(1, "в компании предлагают нелепую прогулку")
    result = suggest_draft_reactions(
        "привет дружище", [irrelevant], score,
    )
    assert result.role == "greeting"
    assert result.reason == "no_relevant_draft"
    assert result.media_ids == ()


def test_explicit_adult_banter_can_be_previewed_only_with_opt_in():
    adult = item(1, "взрослые шутят про нижнее бельё")
    adult["humor_mechanisms"] = ["sexual-innuendo"]
    adult["text"] = "сильным женщинам трусы не нужны"

    blocked = suggest_draft_reactions(
        "лиса с пиздой", [adult], score
    )
    assert blocked.media_ids == ()

    allowed = suggest_draft_reactions(
        "лиса с пиздой", [adult], score, allow_adult_banter=True,
    )
    assert allowed.role == "adult_absurd"
    assert allowed.media_ids == (1,)
    assert allowed.reason == "offline_preview_only"


def test_adult_preference_does_not_sexualize_non_adult_source():
    adult = item(1, "взрослые шутят про нижнее бельё")
    adult["humor_mechanisms"] = ["sexual-innuendo"]
    regular = item(2, "ответить милым смущением на комплимент")
    result = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", [adult, regular], score,
        source_emoji="😊", allow_adult_banter=True,
        visual_role=StickerRole("friendly", ("ответить милым смущением на комплимент",)),
        visual_risk_topics=frozenset(),
    )
    assert result.role == "friendly"
    assert result.media_ids == (2,)


def test_adult_preference_cannot_override_serious_topic_abstention():
    adult = item(1, "взрослые шутят про нижнее бельё")
    adult["humor_mechanisms"] = ["sexual-innuendo"]
    result = suggest_draft_reactions(
        "котёнок действительно умер", [adult], score,
        source_emoji="😉", allow_adult_banter=True,
    )
    assert result.reason == "ambiguous_serious_topic"
    assert result.media_ids == ()


def test_adult_source_requires_topic_specific_reply_context():
    explicit = item(1, "взрослые шутят про нижнее бельё")
    explicit["humor_mechanisms"] = ["sexual-innuendo"]
    explicit["text"] = "сильным женщинам трусы не нужны"
    generic_surreal = item(2, "друг рассказывает абсурдную шутку")
    generic_blush = item(3, "показать милое смущение после комплимента")
    generic_irony = item(4, "иронично отреагировать на разговор")

    result = suggest_draft_reactions(
        "трахать трахать",
        [generic_blush, generic_surreal, generic_irony, explicit],
        score, allow_adult_banter=True,
    )
    assert result.role == "adult_absurd"
    assert result.media_ids == (1,)


def test_adult_opt_in_does_not_expand_to_generic_awkwardness():
    adult = item(1, "взрослые друзья шутят о пошлой теме")
    adult["humor_mechanisms"] = ["sexual-innuendo"]
    generic = item(2, "смущённо отреагировать на нелепый комплимент")
    result = suggest_draft_reactions(
        "порно и секс", [generic, adult], score, allow_adult_banter=True,
    )
    assert result.media_ids == (1,)


def test_observed_visual_act_overrides_unreliable_emoji_only():
    from scripts.reply_auto_role import StickerRole

    greeting = item(1, "ответить на приветствие друга")
    bedtime = item(2, "пожелать другу спокойной ночи")
    visually_read = StickerRole(
        "greeting", ("ответить на приветствие друга",), "assistant_visual_draft",
    )
    result = suggest_draft_reactions(
        "", [bedtime, greeting], score, source_emoji="😴",
        visual_role=visually_read, visual_risk_topics=frozenset(),
    )
    assert result.role == "greeting"
    assert result.media_ids == (1,)


def test_observed_image_risk_vetoes_even_known_ocr():
    from scripts.reply_auto_role import StickerRole

    bedtime = item(1, "пожелать другу спокойной ночи")
    visual = StickerRole("goodnight", ("пожелать спокойной ночи",))
    result = suggest_draft_reactions(
        "спокойной ночи", [bedtime], score,
        visual_role=visual,
        visual_risk_topics=frozenset({"possible_real_world_distress"}),
    )
    assert result.media_ids == ()
    assert result.reason == "unresolved_visual_risks"


def test_unassessed_visual_risk_does_not_default_to_safe():
    from scripts.reply_auto_role import StickerRole

    visually_read = StickerRole("greeting", ("ответить на приветствие",))
    result = suggest_draft_reactions(
        "", [item(1, "ответить на приветствие друга")], score,
        source_emoji="👋", visual_role=visually_read,
    )
    assert result.media_ids == ()
    assert result.reason == "unassessed_visual_risks"


def test_uncertain_visual_observation_disables_emoji_guess():
    from scripts.reply_auto_role import StickerRole

    result = suggest_draft_reactions(
        "", [item(1, "пожелать другу спокойной ночи")], score,
        source_emoji="😴", visual_role=StickerRole("unknown", ()),
        visual_risk_topics=frozenset(),
    )
    assert result.media_ids == ()
    assert result.reason == "unresolved_visual_meaning"


def test_text_visual_role_conflict_abstains():
    from scripts.reply_auto_role import StickerRole

    result = suggest_draft_reactions(
        "привет дружище", [item(1, "ответить на приветствие друга")], score,
        visual_role=StickerRole("goodnight", ("пожелать спокойной ночи",)),
        visual_risk_topics=frozenset(),
    )
    assert result.media_ids == ()
    assert result.reason == "text_visual_role_conflict"


def test_visual_role_without_ocr_needs_specific_counter_queries():
    from scripts.reply_auto_role import StickerRole

    result = suggest_draft_reactions(
        "", [item(1, "ответить на приветствие друга")], score,
        visual_role=StickerRole("greeting", ()),
        visual_risk_topics=frozenset(),
    )
    assert result.media_ids == ()
    assert result.reason == "unresolved_visual_meaning"


def test_unverified_emoji_cannot_authorize_a_reply_from_textless_source():
    entries = [
        item(1, "пожелать другу спокойной ночи"),
        item(2, "ответить на приветствие друга"),
        item(3, "ответить милым смущением на комплимент"),
    ]
    for emoji in ("😴", "👋", "🥰", "🤔", "❤️"):
        result = suggest_draft_reactions("", entries, score, source_emoji=emoji)
        assert result.media_ids == ()
        assert result.reason == "unverified_visual_context"


def test_garbled_ocr_and_emoji_cannot_establish_context():
    entry = item(1, "ответить на дружелюбную улыбку милой реакцией")
    result = suggest_draft_reactions(
        "smilf wmiiy smiiy smile", [entry], score,
        source_emoji="😊", allow_adult_banter=True,
    )
    assert result.media_ids == ()
    assert result.reason == "unverified_visual_context"


def test_explicit_text_role_is_not_overridden_by_mismatching_emoji():
    entries = [
        item(1, "пожелать другу спокойной ночи"),
        item(2, "ответить на приветствие друга"),
    ]
    result = suggest_draft_reactions(
        "привет дружище", entries, score, source_emoji="😴",
    )
    assert result.role == "greeting"
    assert result.media_ids == (2,)


def test_offline_visual_anger_smugness_exhaustion_use_narrow_counter_intents():
    cases = (
        ("anger", "сердито отреагировать на нелепую реплику",
         "друзья в шутку возмущены пустяковой подставой"),
        ("smugness", "ответить самодовольной ухмылкой",
         "хочется самодовольно принять комплимент"),
        ("exhaustion", "ответить усталым сонным жестом",
         "друг шутит что совсем устал после безобидного дела"),
    )
    for role, query, matching_when in cases:
        result = suggest_draft_reactions(
            "", [
                item(11, "пожелать другу спокойной ночи"),
                item(12, "друзья смеются над абсурдной фразой"),
                item(13, matching_when),
            ], lambda tokens, entry: 1.0,
            visual_role=StickerRole(role, (query,)),
            visual_risk_topics=frozenset(),
        )
        assert result.role == role
        assert result.media_ids == (13,), (role, result)


def test_new_visual_role_intents_keep_risk_and_text_conflict_vetoes():
    entry = item(13, "друзья в шутку возмущены пустяковой подставой")
    role = StickerRole("anger", ("сердито отреагировать на нелепую реплику",))
    risk = suggest_draft_reactions(
        "", [entry], score, visual_role=role,
        visual_risk_topics=frozenset({"threat"}),
    )
    assert risk.media_ids == ()
    assert risk.reason == "unresolved_visual_risks"
    conflict = suggest_draft_reactions(
        "привет дружище", [entry], score, visual_role=role,
        visual_risk_topics=frozenset(),
    )
    assert conflict.media_ids == ()
    assert conflict.reason == "text_visual_role_conflict"
