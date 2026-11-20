"""Offline adapter for DSTC10-MOD Task 2 public evaluation instances.

The reference answer is kept OUT of the ranker view. Official Task 2
includes the intended TEXT reply in the dialogue history: performance on
this benchmark is NOT performance for sticker-only Russian Telegram replies.
Data and its copyright remain with the dataset owners.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PublicStickerCase:
    case_index: int
    history: tuple[dict, ...]
    candidate_ids: tuple[str, ...]
    target_reply_text_is_in_history: bool = True
    has_independently_verified_humor: bool = False


def _validate(cases: Any) -> list[dict]:
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("expected a nonempty list of official Task 2 cases")
    result = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("malformed Task 2 case")
        history = case.get("history")
        candidate = case.get("candidate")
        answer = case.get("answer")
        if (
            not isinstance(history, list) or not history
            or any(
                not isinstance(turn, dict)
                or not isinstance(turn.get("speaker_id"), str)
                or not turn["speaker_id"].strip()
                or ("txt" in turn and not isinstance(turn["txt"], str))
                or ("img_id" in turn and not isinstance(turn["img_id"], str))
                for turn in history
            )
            or not isinstance(candidate, dict)
            or not isinstance(answer, dict)
        ):
            raise ValueError("invalid dialogue history or target")
        ids = candidate.get("set")
        target = answer.get("img_id")
        speaker = candidate.get("speaker_id")
        if (
            not isinstance(ids, list) or not ids
            or any(not isinstance(s, str) or not s.strip() for s in ids)
            or len(ids) != len(set(ids))
            or not isinstance(target, str) or target not in ids
            or not isinstance(speaker, str) or not speaker.strip()
            or speaker != answer.get("speaker_id")
        ):
            raise ValueError("invalid candidate pool or ground truth")
        result.append(case)
    return result


def split_dstc10_by_opening(
    cases: Any, *, modulus: int = 5, remainder: int = 0,
) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """Partition by first TWO dialogue turns, not independent reply rows.

    A single original conversation in DSTC10 validation can yield several
    different reply instances. Naive row splitting would leak its dialogue
    into both training and evaluation. This stable 80/20 group split avoids
    that leakage for the default modulus=5/remainder=0.

    Training labels in the returned cases must NEVER be passed into a test
    ranker; use public_dstc10_task2_inputs on the evaluation partition.
    """
    if (
        type(modulus) is not int or modulus < 2
        or type(remainder) is not int or not 0 <= remainder < modulus
    ):
        raise ValueError("invalid group split modulus or remainder")
    validated = _validate(cases)
    train, evaluation = [], []
    for case in validated:
        if len(case["history"]) < 2:
            raise ValueError("at least two history turns needed to group dialogues")
        prefix = json.dumps(
            case["history"][:2], sort_keys=True, ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        (evaluation if int(digest[:12], 16) % modulus == remainder else train).append(case)
    if not train or not evaluation:
        raise ValueError("both group-disjoint partitions must be nonempty")
    return tuple(train), tuple(evaluation)


def public_dstc10_task2_inputs(cases: Any) -> tuple[PublicStickerCase, ...]:
    """Give a ranker dialogue and candidate IDs, never its answer label."""
    validated = _validate(cases)
    return tuple(
        PublicStickerCase(
            case_index=i,
            history=tuple(deepcopy(case["history"])),
            candidate_ids=tuple(case["candidate"]["set"]),
        )
        for i, case in enumerate(validated)
    )


def score_dstc10_task2_rankings(
    cases: Any, rankings: Any,
) -> dict:
    """Evaluate a single-positive retrieval set, counting abstentions as misses.

    AP equals reciprocal rank for one relevant sticker; therefore MAP=MRR
    here. Do not apply the result to human humor quality or live auto-send.
    """
    validated = _validate(cases)
    if not isinstance(rankings, dict) or set(rankings) != set(range(len(validated))):
        raise ValueError("rankings must cover every case index")
    hits1 = hits3 = abstained = 0
    reciprocal_total = 0.0
    sizes = []
    for i, case in enumerate(validated):
        choices = case["candidate"]["set"]
        ranked = rankings[i]
        if (
            not isinstance(ranked, (tuple, list))
            or any(not isinstance(mid, str) or mid not in choices for mid in ranked)
            or len(ranked) != len(set(ranked))
        ):
            raise ValueError("invalid candidate ranking")
        sizes.append(len(choices))
        abstained += not bool(ranked)
        target = case["answer"]["img_id"]
        if target not in ranked:
            continue
        pos = ranked.index(target) + 1
        hits1 += pos == 1
        hits3 += pos <= 3
        reciprocal_total += 1 / pos
    n = len(validated)
    return {
        "cases": n,
        "hits_at_1": hits1,
        "hits_at_3": hits3,
        "recall_at_1": round(hits1 / n, 6),
        "recall_at_3": round(hits3 / n, 6),
        "mrr": round(reciprocal_total / n, 6),
        "map": round(reciprocal_total / n, 6),
        "abstained": abstained,
        "candidate_pool_sizes": sizes,
        "target_text_in_input": True,
        "not_a_human_quality_evaluation": True,
        "production_eligible": False,
    }
