"""Only an explicit source-trigger in use_when counts as a proposed relation."""
from scripts.reply_relation_evidence import directed_trigger_phrases


def entry(*phrases):
    return {"use_when": list(phrases)}


def test_explicit_response_to_speech_act_can_be_detected():
    assert directed_trigger_phrases("greeting", entry("друг здоровается"))
    assert directed_trigger_phrases(
        "label", entry("друг в шутку навешивает на тебя нелепый ярлык")
    )
    assert directed_trigger_phrases(
        "insult", entry("отмахнуться от безобидной подначки")
    )
    assert directed_trigger_phrases(
        "boast", entry("нужно скептически оценить нелепое хвастовство")
    )


def test_same_emotion_only_is_not_a_directional_reply():
    for role, description in (
        ("anger", "друзья в шутку возмущены пустяковой подставой"),
        ("smugness", "хочется самодовольно принять комплимент"),
        ("exhaustion", "хочется мило изобразить сонного котика"),
        ("friendly", "ответить дружелюбным подмигиванием"),
        ("question", "отмахнуться от излишне любопытного вопроса"),
    ):
        assert directed_trigger_phrases(role, entry(description)) == ()


def test_matching_role_is_required_even_if_text_identical():
    assert directed_trigger_phrases("greeting", entry("отмахнуться от подначки")) == ()
    assert directed_trigger_phrases("insult", entry("друг здоровается")) == ()
    assert directed_trigger_phrases("label", entry("изобразить ярлык")) == ()


def test_malformed_metadata_and_unknown_role_fail_closed():
    for obj in ({}, {"use_when": None}, {"use_when": "друг здоровается"},
                {"use_when": ["друг здоровается", 1]},
                {"use_when": ["друг здоровается", ""]}):
        assert directed_trigger_phrases("greeting", obj) == ()
    assert directed_trigger_phrases("adult_absurd", entry("друг здоровается")) == ()
    assert directed_trigger_phrases("greeting", entry("случайная тема")) == ()
