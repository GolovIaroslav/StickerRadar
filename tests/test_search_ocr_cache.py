"""OCR caches cannot change ranking, retain old captions as current or grow without bound."""
from app import search


def test_cached_ocr_features_are_immutable_and_bounded():
    text = "мне плoxo"
    search._ocr_tokens.cache_clear()
    first = search._ocr_tokens(text)
    second = search._ocr_tokens(text)
    assert isinstance(first, tuple) and first is second
    assert search._ocr_tokens.cache_info().hits >= 1
    assert search._ocr_tokens.cache_info().maxsize <= 8192
    assert search._ocr_token_key.cache_info().maxsize <= 16384
    assert search._ocr_stem.cache_info().maxsize <= 16384
    assert search._ocr_state_line.cache_info().maxsize <= 8192
    assert search._ocr_normalized_line.cache_info().maxsize <= 8192


def test_changed_ocr_text_uses_new_cache_key_not_stale_features():
    original = "ты мой хороший друг"
    fixed = "ты мой лучший друг"
    query = "лучший друг"
    search._ocr_tokens.cache_clear()
    search._ocr_state_line.cache_clear()
    search._ocr_normalized_line.cache_clear()
    before = search.ocr_text_match_score(query, original)
    after = search.ocr_text_match_score(query, fixed)
    assert after > before
    assert search._ocr_state_line(original) != search._ocr_state_line(fixed)
    assert search._ocr_normalized_line(original) != search._ocr_normalized_line(fixed)


def test_cached_text_helpers_preserve_special_characters_and_short_caption_cases():
    cases = [
        ("", ""), ("a an the", "the"), ("плохо", "плoxo"),
        ("не ругайся матом", "а ты хороший мальчик"),
        ("мыться", "mытся"),
        ("Я чувствую себя хуёво", "те плохо бнись об стенку"),
        ("hello world", "another HELLO WORLD!!!"),
    ]
    for query, caption in cases:
        first = search.ocr_text_match_score(query, caption)
        second = search.ocr_text_match_score(query, caption)
        assert first == second
        assert search._ocr_phrase_bonus(query, caption) == search._ocr_phrase_bonus(query, caption)



def test_word_similarity_cache_matches_difflib_exactly():
    from difflib import SequenceMatcher

    search._ocr_approx_ratio.cache_clear()
    for left, right in (
        ("злость", "злост"), ("bad", "sad"), ("hello", "hello"),
        ("mother", "father"), ("пятница", "пянтица"),
    ):
        expected = SequenceMatcher(None, left, right).ratio()
        assert search._ocr_approx_ratio(left, right) == expected
        assert search._ocr_approx_ratio(left, right) == expected
    details = search._ocr_approx_ratio.cache_info()
    assert details.hits >= 5
    assert details.maxsize == 65536


def test_changed_ocr_tokens_cannot_inherit_old_pair_scores():
    search._ocr_approx_ratio.cache_clear()
    first = search.ocr_text_match_score("пятница", "пятница")
    second = search.ocr_text_match_score("пятница", "пятницаа")
    assert first >= second
    assert search._ocr_approx_ratio.cache_info().currsize <= 65536
