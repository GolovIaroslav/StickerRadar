"""OCR-tolerant retrieval tests; only experimental catalog, not the live bot."""

from scripts.reply_ocr_similarity import make_ocr_similarity_scorer


def item(mid, use_when, *, tags=(), text=None, description=""):
    return {
        "media_id": mid,
        "use_when": list(use_when),
        "tags": list(tags),
        "text": text,
        "description": description,
    }


def test_joined_russian_words_and_inflected_forms_can_match():
    candidates = [
        item(1, ["взрослые шутят о фембоях"], tags=["фембой"]),
        item(2, ["сообщение про красивый праздник"], tags=["поздравление"]),
    ]
    scorer = make_ocr_similarity_scorer(candidates)
    tokens = ["сыновьястановятсяфембоями"]
    assert scorer(tokens, candidates[0]) > scorer(tokens, candidates[1]) == 0


def test_ocr_with_yo_and_punctuation_is_normalized():
    candidates = [
        item(1, ["котенок хочет спать"], tags=["сон"]),
        item(2, ["глаза горят от денег"], tags=["деньги"]),
    ]
    scorer = make_ocr_similarity_scorer(candidates)
    assert scorer(["КОТЁНОК!!!", "спать"], candidates[0]) > scorer(
        ["КОТЁНОК!!!", "спать"], candidates[1]
    )


def test_no_match_produces_zero_instead_of_random_suggestion():
    candidates = [
        item(1, ["пожелать спокойной ночи"], tags=["сон", "отдых"]),
    ]
    scorer = make_ocr_similarity_scorer(candidates)
    assert scorer(["непривязанный", "разнородный", "поток"], candidates[0]) == 0


def test_context_field_scores_more_than_reply_text_echo():
    candidates = [
        item(1, ["друг рассказывает о картошке"], tags=["обед"]),
        item(2, ["шутка про внезапное богатство"], text="картошка картошка картошка"),
    ]
    scorer = make_ocr_similarity_scorer(candidates)
    assert scorer(["картошка"], candidates[0]) > scorer(["картошка"], candidates[1])


def test_no_borrowing_from_avoid_when_field():
    candidates = [
        item(1, ["все довольны"], tags=["победа"]),
        item(2, ["друг устал после игры"], tags=["усталость"]),
    ]
    candidates[0]["avoid_when"] = ["котенок погиб"]
    scorer = make_ocr_similarity_scorer(candidates)
    assert scorer(["котенок", "погиб"], candidates[0]) == 0


def test_scorer_remains_finite_for_empty_query():
    candidates = [item(1, ["смешное приветствие"])]
    scorer = make_ocr_similarity_scorer(candidates)
    assert scorer([], candidates[0]) == 0
