from types import SimpleNamespace

import pytest

from scripts.reply_message_evidence import extract_message_evidence


def msg(*, sticker=None, animation=None, document=None, caption=None,
        text=None, reply_to_message=None, forward_origin=None):
    return SimpleNamespace(
        sticker=sticker, animation=animation, document=document,
        caption=caption, text=text, reply_to_message=reply_to_message,
        forward_origin=forward_origin,
    )


def test_unaccompanied_sticker_provides_no_chat_context():
    target = object()
    evidence = extract_message_evidence(msg(sticker=target), target)
    assert evidence.media_location == "attached"
    assert evidence.media_caption is None
    assert evidence.owner_text is None
    assert evidence.reply_parent_text is None
    assert evidence.has_chat_history is False
    assert evidence.risk_assessed is False
    assert evidence.tone_known is False


def test_attached_gif_caption_is_not_history_or_owner_reply_text():
    target = object()
    evidence = extract_message_evidence(
        msg(animation=target, caption="  смешной   текст\nмема  "), target
    )
    assert evidence.media_caption == "смешной текст мема"
    assert evidence.owner_text is None
    assert evidence.reply_parent_text is None
    assert evidence.has_chat_history is False


def test_text_reply_to_sticker_keeps_user_text_separate_from_media_caption():
    target = object()
    replied = msg(sticker=target, caption="мем из старой переписки")
    evidence = extract_message_evidence(
        msg(text="подбери на это возражение", reply_to_message=replied), target
    )
    assert evidence.media_location == "replied_to"
    assert evidence.media_caption == "мем из старой переписки"
    assert evidence.owner_text == "подбери на это возражение"
    assert evidence.reply_parent_text is None


def test_media_replies_to_text_but_does_not_claim_full_history():
    target = object()
    evidence = extract_message_evidence(
        msg(sticker=target, reply_to_message=msg(text="мне сейчас очень плохо")),
        target,
    )
    assert evidence.media_location == "attached"
    assert evidence.reply_parent_text == "мне сейчас очень плохо"
    assert evidence.owner_text is None
    assert evidence.has_chat_history is False
    assert evidence.tone_known is False
    assert evidence.risk_assessed is False


def test_attached_media_takes_precedence_over_replied_media_and_caption():
    target = object()
    prior = msg(sticker=object(), caption="не тот мем", text="не моя реплика")
    evidence = extract_message_evidence(
        msg(sticker=target, caption="мой мем", reply_to_message=prior), target
    )
    assert evidence.media_caption == "мой мем"
    assert evidence.reply_parent_text is None
    assert evidence.owner_text is None


def test_forwarded_evidence_is_marked_without_inferring_sender_intent():
    target = object()
    evidence = extract_message_evidence(
        msg(text="что ответить?", reply_to_message=msg(
            sticker=target, forward_origin=object(),
        )), target,
    )
    assert evidence.is_forwarded is True
    assert evidence.owner_text == "что ответить?"
    assert evidence.has_chat_history is False


def test_nested_reply_does_not_fetch_or_use_grandparent():
    target = object()
    nested = msg(text="глубокая история")
    prior = msg(sticker=target, reply_to_message=nested)
    evidence = extract_message_evidence(msg(text="реакция", reply_to_message=prior), target)
    assert evidence.owner_text == "реакция"
    assert evidence.reply_parent_text is None
    assert evidence.has_chat_history is False


def test_reject_overlong_nonprintable_or_nonstring_context_whole():
    target = object()
    evidence = extract_message_evidence(
        msg(animation=target, caption="a" * 241,
            reply_to_message=msg(text="опасно\u202eнеполный контекст")), target
    )
    assert evidence.media_caption is None
    assert evidence.reply_parent_text is None
    evidence = extract_message_evidence(msg(sticker=target, caption=123), target)
    assert evidence.media_caption is None


def test_target_must_belong_to_message_or_its_one_reply():
    with pytest.raises(ValueError):
        extract_message_evidence(msg(sticker=object()), object())
    with pytest.raises(ValueError):
        extract_message_evidence(msg(sticker=object()), None)



def test_actual_bot_selector_hands_over_exact_reply_target():
    from app.bot import _select_visual_target

    target = object()
    other = object()
    parent = msg(sticker=target, caption="контекст к этому стикеру")
    incoming = msg(
        text="подскажи ответ",
        reply_to_message=parent,
    )
    assert _select_visual_target(incoming) is target
    evidence = extract_message_evidence(incoming, _select_visual_target(incoming))
    assert evidence.media_location == "replied_to"
    assert evidence.media_caption == "контекст к этому стикеру"
    assert evidence.owner_text == "подскажи ответ"
    with pytest.raises(ValueError):
        extract_message_evidence(incoming, other)
