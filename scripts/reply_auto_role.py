"""Conservative conversational-act heuristics for *offline* sticker OCR previews.

This reads words INSIDE an incoming meme, not the chat participant's intent.
It is not evidence of safety, consent, recipient age, or real-world distress,
and must not be wired into the production bot without independent validation.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class StickerRole:
    role: str
    counter_queries: tuple[str, ...]
    reason: str = "lexical_cue_not_verified_context"


_UNKNOWN = StickerRole("unknown", (), "insufficient_text")

# Common English function words distinguish natural phrases from OCR junk.
_ENGLISH_FUNCTION_WORDS = frozenset({
    "a", "am", "are", "can", "do", "does", "for", "from",
    "has", "have", "here", "i", "is", "it", "me", "my", "not",
    "our", "the", "this", "to", "we", "what", "with", "you", "your",
})


def has_readable_unclassified_ocr(ocr_text: str) -> bool:
    """Refuse an emoji-only guess when legible speech has unknown intent.

    This is a conservative text-quality guard, not language understanding.
    """
    normalized = unicodedata.normalize("NFKC", ocr_text).casefold().replace("ё", "е")
    cyrillic = re.findall(r"[а-я]{3,}", normalized)
    if cyrillic:
        # Even a short, legible one-word reply ("нет", "ладно") cannot
        # safely be replaced with an arbitrary pack author's emoji.
        return True
    latin = re.findall(r"[a-z]+", normalized)
    return sum(word in _ENGLISH_FUNCTION_WORDS for word in latin) >= 2

_ROLES: dict[str, tuple[str, ...]] = {
    "goodnight": (
        "в ответ пожелать спокойной ночи",
        "пожелать другу сладких снов",
    ),
    "greeting": (
        "ответить на приветствие друга",
        "весело поздороваться в чате",
    ),
    "thanks": (
        "в шутку поблагодарить или ответить на благодарность",
        "милое дружеское одобрение",
    ),
    "question": (
        "ответить на нелепый вопрос с юмором",
        "выразить недоумение смешной реакцией",
    ),
    "insult": (
        "в шутку возразить грубому подколу друга",
        "саркастично ответить на безобидное оскорбление",
    ),
    "label": (
        "друг в шутку навешивает на тебя нелепый ярлык",
        "самоиронично согласиться с нелепой характеристикой",
    ),
    "interjection": (
        "хочется преувеличенно согласиться с шуткой",
        "весело поддержать смешное восклицание",
    ),
    "adult_absurd": (
        "взрослые обмениваются абсурдными пошлыми шутками",
        "ответить на непристойный мем иронией",
    ),
    "affection": (
        "ответить на комплимент с улыбкой",
        "дружеская нежность в ответ на признание",
    ),
    "boast": (
        "подколоть друга за хвастовство в игре",
        "в шутку преувеличенно похвалить успех",
    ),
    "sad": (
        "пожалеть друга после неудачи в игре",
        "мягко поддержать или подбодрить",
    ),
}


def infer_sticker_role(ocr_text: str) -> StickerRole:
    text = " ".join(
        unicodedata.normalize("NFKC", ocr_text).casefold()
        .replace("ё", "е").split()
    )
    if not text:
        return _UNKNOWN
    # A standalone sticker quote is not reliable evidence that serious harm
    # is a joke. Never automatically invent a comedy-ready situation here.
    if re.search(r"умер|умира|самоуб|суицид|уби(й|л)|насил|похорон|труп", text):
        return StickerRole("unknown", (), "ambiguous_serious_topic")
    words = re.findall(r"[^\W_]+", text)
    if len(words) < 2:
        single = re.sub(r"[^а-яa-z]", "", text)
        role = {
            "привет": "greeting",
            "спасибо": "thanks",
            "благодарю": "thanks",
            "спать": "goodnight",
            "спати": "goodnight",
        }.get(single)
        return StickerRole(role, _ROLES[role]) if role else _UNKNOWN
    if len(set(words)) <= 2 and len(words) >= 3 and all(len(w) <= 3 for w in words):
        if len(set(words)) == 1 and words[0] in {"op", "оп", "ура", "вау"}:
            return StickerRole("interjection", _ROLES["interjection"])
        return _UNKNOWN
    if re.search(r"спокойной ноч|доброй ноч|сладких снов|баиньки|спати", text):
        key = "goodnight"
    elif re.search(r"\bпривет\b|\bhello\b|\bздравствуй|доброе утро", text):
        key = "greeting"
    elif re.search(r"спасибо|благодарю|спс\b|thank you", text):
        key = "thanks"
    elif (
        ("ваш" in text or "тво" in text or "ты " in text)
        and re.search(r"становят|называют|считают|фембо|ярлык", text)
    ):
        key = "label"
    elif re.search(r"иди нахуй|пошел нахуй|гнида|долбоеб|еблан|тупой", text):
        key = "insult"
    elif re.search(r"\bпизд(?:а|у|ы|е|ой|ою)\b|\b(?:вз|до|по)?дроч|\b(?:не|по|от|вы|за)?трах|\b(?:запах)?секс|\bпорно|\bэрот", text):
        # A literal anatomical word can indicate adult banter, but "пиздец"
        # (exasperation), "пиздеть" (lying), "метрах" and "страх" are not sexual acts.
        key = "adult_absurd"
    elif re.search(r"люблю|обожаю|love you|милый|красивая", text):
        key = "affection"
    elif re.search(r"победил|я лучший|я крутой|самый лучший|выиграл", text):
        key = "boast"
    elif re.search(r"грустно|плачу|расстроен|проиграл|мне плохо", text):
        key = "sad"
    elif "?" in text:
        key = "question"
    else:
        return _UNKNOWN
    return StickerRole(key, _ROLES[key])


_EMOJI_ROLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "❤": ("affection", _ROLES["affection"]),
    "💖": ("affection", _ROLES["affection"]),
    "💕": ("affection", _ROLES["affection"]),
    "🥰": ("affection", _ROLES["affection"]),
    "👍": ("agreement", _ROLES["interjection"]),
    "✅": ("agreement", _ROLES["interjection"]),
    "😊": ("friendly", (
        "ответить на дружелюбную улыбку милой реакцией",
        "весело порадоваться вместе с другом",
    )),
    "🙂": ("friendly", (
        "ответить на дружелюбную улыбку милой реакцией",
        "весело порадоваться вместе с другом",
    )),
    "😉": ("friendly", (
        "ответить на дружелюбную улыбку милой реакцией",
        "весело порадоваться вместе с другом",
    )),
    "😂": ("laughter", (
        "посмеяться над смешной шуткой друга",
        "ответить на очень забавную историю",
    )),
    "🤣": ("laughter", (
        "посмеяться над смешной шуткой друга",
        "ответить на очень забавную историю",
    )),
    "😆": ("laughter", (
        "посмеяться над смешной шуткой друга",
        "ответить на очень забавную историю",
    )),
    "😴": ("goodnight", _ROLES["goodnight"]),
    "💤": ("goodnight", _ROLES["goodnight"]),
    "🌙": ("goodnight", _ROLES["goodnight"]),
    "😔": ("sad", (
        "сочувствие и поддержка без насмешек",
        "поддержать грустного друга",
    )),
    "😢": ("sad", (
        "сочувствие и поддержка без насмешек",
        "поддержать грустного друга",
    )),
    "😭": ("sad", (
        "сочувствие и поддержка без насмешек",
        "поддержать грустного друга",
    )),
    "🤡": ("self_mockery", (
        "друг в шутку выставляет себя клоуном",
        "подколоть нелепую ошибку",
    )),
    "😳": ("embarrassment", (
        "друг смущается после неловкого признания",
        "шутливо поддержать застенчивого друга",
    )),
    "👋": ("greeting", _ROLES["greeting"]),
    "❓": ("question", _ROLES["question"]),
    "🤔": ("question", _ROLES["question"]),
    "🥳": ("celebration", (
        "поздравить друга с победой",
        "смешная радостная реакция на успех",
    )),
    "🎉": ("celebration", (
        "поздравить друга с победой",
        "смешная радостная реакция на успех",
    )),
}
_SENSITIVE_EMOJI = {"🆘", "🚨", "⚠"}


def infer_emoji_role(emoji: str) -> StickerRole:
    """A narrow optional hint from Telegram metadata, never source intent proof.

    Animal, decoration, identity and composite emoji are intentionally unknown.
    Emoji hints must not override OCR or an ambiguous serious situation.
    """
    norm = emoji.strip().replace("\ufe0f", "")
    if norm in _SENSITIVE_EMOJI:
        return StickerRole("unknown", (), "sensitive_emoji")
    match = _EMOJI_ROLES.get(norm)
    if not match:
        return _UNKNOWN
    return StickerRole(match[0], match[1], "emoji_hint_unverified")
