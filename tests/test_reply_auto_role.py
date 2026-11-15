"""Automatic *offline* conversational-role inference for sticker OCR."""

from scripts.reply_auto_role import infer_sticker_role


def test_reciprocal_greeting():
    decision = infer_sticker_role("Спокойной ночи!")
    assert decision.role == "goodnight"
    assert any("ответ" in item for item in decision.counter_queries)


def test_rude_banter_is_not_mistaken_for_a_pleasantry():
    decision = infer_sticker_role("Иди нахуй гнида")
    assert decision.role == "insult"
    assert any("подкол" in item or "возраж" in item for item in decision.counter_queries)


def test_accusatory_label_detected_even_in_glued_ocr():
    decision = infer_sticker_role("именноиззаэтого ваши сыновьястановятсяфембоями")
    assert decision.role == "label"
    assert len(decision.counter_queries) >= 1


def test_repeated_interjection_is_not_a_semantic_story():
    decision = infer_sticker_role("OP OP OP OP")
    assert decision.role == "interjection"
    assert all("согласи" in s or "поддерж" in s for s in decision.counter_queries)


def test_real_harm_ambiguity_abstains_even_if_suggested_as_a_meme():
    decision = infer_sticker_role("котёнок действительно умер")
    assert decision.role == "unknown"
    assert decision.reason == "ambiguous_serious_topic"
    assert decision.counter_queries == ()


def test_noisy_or_empty_ocr_does_not_generate_random_answers():
    for text in ("", "я", "a bc", "plusgolos ru plusgolos ru"):
        decision = infer_sticker_role(text)
        assert decision.role == "unknown"
        assert decision.counter_queries == ()


def test_adult_banter_can_generate_only_offline_suggestions():
    decision = infer_sticker_role("лиса с пиздой")
    assert decision.role == "adult_absurd"
    assert decision.counter_queries


def test_question_has_distinct_reply_role():
    decision = infer_sticker_role("Ты вообще меня слышишь?")
    assert decision.role == "question"
    assert decision.counter_queries


def test_emoji_hint_fills_unknown_ocr_without_guessing_animals():
    from scripts.reply_auto_role import infer_emoji_role

    assert infer_emoji_role("❤️").role == "affection"
    assert infer_emoji_role("❤").role == "affection"
    assert infer_emoji_role("👍").role == "agreement"
    assert infer_emoji_role("😊").role == "friendly"
    for value in ("🦊", "🐱", "🖼", "🌟", "👺", "🫄", "", "🤨🤨"):
        assert infer_emoji_role(value).role == "unknown"


def test_danger_emoji_does_not_turn_into_joke():
    from scripts.reply_auto_role import infer_emoji_role

    for value in ("🆘", "🚨", "🆘️"):
        role = infer_emoji_role(value)
        assert role.role == "unknown"
        assert role.reason == "sensitive_emoji"


def test_emoji_is_not_permitted_to_override_explicit_ocr():
    from scripts.reply_auto_role import infer_emoji_role, infer_sticker_role

    assert infer_sticker_role("иди нахуй гнида").role == "insult"
    assert infer_emoji_role("❤️").role == "affection"


def test_emoji_gives_context_for_known_weak_ocr():
    from scripts.reply_auto_role import infer_emoji_role, infer_sticker_role

    assert infer_sticker_role("smilf wmiiy smiiy smile").role == "unknown"
    assert infer_emoji_role("😊").role == "friendly"


def test_multiple_emoji_are_ambiguous_and_abstain():
    from scripts.reply_auto_role import infer_emoji_role

    assert infer_emoji_role("🤡😎").role == "unknown"


def test_single_word_greetings_and_thanks_keep_their_speech_act():
    for text,role in (
        ("Привет!", "greeting"),
        ("СПАСИБО", "thanks"),
        ("Спать!", "goodnight"),
    ):
        decision = infer_sticker_role(text)
        assert decision.role == role
        assert decision.counter_queries


def test_unclassified_short_cyrillic_word_blocks_emoji_substitution():
    from scripts.reply_auto_role import has_readable_unclassified_ocr

    for text in ("Нет", "НЕНАВИЖУ", "ЛАДНО"):
        assert has_readable_unclassified_ocr(text)
    assert not has_readable_unclassified_ocr("smilf wmiiy smiiy smile")


def test_profane_exclamation_is_not_mistaken_for_sexual_banter():
    from scripts.reply_auto_role import infer_sticker_role

    for source in (
        "Ну это пиздец, типа ваще",
        "пиздец ты пизд5ц ты няшка",
        "Мне пиздец",
    ):
        decision = infer_sticker_role(source)
        assert decision.role != "adult_absurd"
        assert decision.counter_queries == () or decision.role == "exasperation"


def test_sexually_explicit_ocr_still_classified_as_adult_banter():
    from scripts.reply_auto_role import infer_sticker_role

    for source in (
        "лиса с пиздой",
        "я бы трахнул",
        "взрослые про секс и порно",
        "дрочу и дрочу",
        "чай обжёг мне язык, пизда бы так не поступила",
    ):
        assert infer_sticker_role(source).role == "adult_absurd"


def test_swearing_about_lying_does_not_imply_explicit_sex():
    from scripts.reply_auto_role import infer_sticker_role

    assert infer_sticker_role("я обожаю пиздеть").role != "adult_absurd"
    assert infer_sticker_role("он просто пиздел").role != "adult_absurd"


def test_ambiguous_severe_topics_precede_profane_exclamation():
    from scripts.reply_auto_role import infer_sticker_role

    result = infer_sticker_role("котенок умер, пиздец")
    assert result.role == "unknown"
    assert result.reason == "ambiguous_serious_topic"


def test_metres_and_fear_are_not_sexual_keywords():
    from scripts.reply_auto_role import infer_sticker_role

    for source in (
        "я в 20 метрах от твоего дома",
        "это какой-то страх и ужас",
        "нет, я не боюсь страха",
    ):
        assert infer_sticker_role(source).role != "adult_absurd"


def test_actual_sexual_verbs_still_trigger_adult_banter():
    from scripts.reply_auto_role import infer_sticker_role

    for source in (
        "я бы трахнул",
        "потрахай меня",
        "не трахать не трахать",
        "нетрахать нетрахать",
    ):
        assert infer_sticker_role(source).role == "adult_absurd"


def test_prefixed_explicit_verbs_are_not_lost_by_word_boundaries():
    from scripts.reply_auto_role import infer_sticker_role

    for source in (
        "просит оттрахайте меня",
        "написали вытрахать меня",
        "он весь вздрочен",
        "я додрочился сегодня",
        "тут запахсекса в комнате",
    ):
        assert infer_sticker_role(source).role == "adult_absurd"


def test_mention_of_identity_is_not_explicit_sexual_act():
    from scripts.reply_auto_role import infer_sticker_role

    for source in (
        "я пансексуального гендерквира видел",
        "сегодня привет гомосексуалисты",
        "где страх там новые возможности",
    ):
        assert infer_sticker_role(source).role != "adult_absurd"
