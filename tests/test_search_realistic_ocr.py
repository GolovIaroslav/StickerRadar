from __future__ import annotations


def test_ocr_text_score_finds_partial_russian_meaningful_overlap():
    from app.search import ocr_text_match_score

    score = ocr_text_match_score(
        "Я чувствую себя плохо",
        "те плохо бнись 0б стенку и сuает хоппо",
    )

    assert score >= 0.35


def test_ocr_text_score_prioritizes_exact_help_phrase_over_generic_visual_match():
    from app.search import ocr_text_match_score

    target = ocr_text_match_score(
        "помогите мне чёрт!",
        "да помогите блять жак фреско",
    )
    unrelated = ocr_text_match_score(
        "помогите мне чёрт!",
        "мм ооаоаа",
    )

    assert target > unrelated
    assert target >= 0.35


def test_ocr_text_score_handles_yo_punctuation_and_latin_lookalikes():
    from app.search import ocr_text_match_score

    assert ocr_text_match_score("чёрт помогите", "да помогите блять") > 0.0
    assert ocr_text_match_score("плохо", "плoxo") > 0.0


def test_ocr_text_score_recognizes_garbled_mne_plokho_context():
    from app.search import ocr_text_match_score

    contextual = ocr_text_match_score("Я чувствую себя плохо", "те плохо бнись")
    unrelated = ocr_text_match_score("Я чувствую себя плохо", "плохое место")

    assert contextual > unrelated


def test_ocr_text_score_recognizes_colloquial_bad_feeling_synonym():
    from app.search import ocr_text_match_score

    contextual = ocr_text_match_score(
        "я чувствую себя хуёво",
        "те плохо бнись об стенку и станет хорошо",
    )
    unrelated = ocr_text_match_score("я чувствую себя хуёво", "плохое место")

    assert contextual >= 0.55
    assert contextual > unrelated


def test_ocr_text_score_ignores_function_words_that_create_false_matches():
    from app.search import ocr_text_match_score

    assert ocr_text_match_score("не ругайся матом", "а ты хороший мальчик") == 0.0


def test_ocr_text_score_does_not_match_one_character_ocr_noise_as_a_word():
    from app.search import ocr_text_match_score

    assert ocr_text_match_score("не ругайся матом", "m") == 0.0


def test_fts_query_excludes_russian_function_words():
    from app.search import _fts_query_str

    assert _fts_query_str("не ругайся матом") == '"ругайся"* OR "матом"*'


def test_english_function_words_cannot_activate_ocr_fuzzy_ranking():
    from app.search import _fts_query_str, ocr_text_match_score

    assert ocr_text_match_score(
        "this Friday sucks", "this person has an issue"
    ) == 0.0
    assert ocr_text_match_score(
        "a sleepy fox just woke up", "I just wanna die"
    ) == 0.0
    assert _fts_query_str("this Friday sucks", operator="AND") == (
        '"Friday"* AND "sucks"*'
    )
    assert _fts_query_str("a an in the") is None


def test_cyrillic_dominant_ocr_repairs_latin_h_in_short_word():
    from app.search import _ocr_token_key, ocr_text_match_score

    assert _ocr_token_key("поh") == _ocr_token_key("пон")
    assert ocr_text_match_score("пон", "поh") >= 0.95


def test_cyrillic_dominant_ocr_recovers_missing_soft_sign_before_tsya():
    from app.search import ocr_text_match_score

    assert ocr_text_match_score("мыться", "mытся") >= 0.95


def test_cyrillic_ocr_repair_does_not_touch_english_mixed_confusable():
    from app.search import _ocr_token_key, ocr_text_match_score

    assert _ocr_token_key("hеllo") == _ocr_token_key("hello")
    assert ocr_text_match_score("this Friday sucks", "this person has an issue") == 0.0
    assert ocr_text_match_score("нет", "hеt") == 0.0
