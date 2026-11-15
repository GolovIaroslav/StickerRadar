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
