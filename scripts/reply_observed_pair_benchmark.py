"""Offline audit of observed, linked sticker-to-sticker responses.

Uses only public message IDs, reply links, timestamps, sticker filenames and
speaker equality; never reads chat text or sticker image pixels. Observed
response != human-rated relevant/funny, and this code never enables sending.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import floor
from typing import Any


@dataclass(frozen=True)
class ObservedReply:
    source_sticker: str
    reply_sticker: str
    reply_sender: str
    timestamp: datetime
    delay_seconds: float


def _indexed_messages(messages: Any) -> tuple[dict[str, dict], list[dict]]:
    if not isinstance(messages, list):
        raise ValueError("expected a list of public conversation messages")
    by_id = {}
    parsed = []
    for raw in messages:
        if not isinstance(raw, dict):
            raise ValueError("malformed conversation row")
        mid = raw.get("message_id")
        sender = raw.get("from_id")
        stamp = raw.get("datetime")
        if (
            not isinstance(mid, str) or not mid
            or (sender is not None and (
                not isinstance(sender, str) or not sender
            ))
            or not isinstance(stamp, str)
            or (raw.get("sticker") is not None and
                not isinstance(raw["sticker"], str))
            or (raw.get("reply_to") is not None and
                not isinstance(raw["reply_to"], str))
        ):
            raise ValueError("invalid public conversation field")
        if mid in by_id:
            raise ValueError("duplicate message id")
        try:
            timestamp = datetime.fromisoformat(stamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid timestamp") from exc
        row = {
            "id": mid,
            "sender": sender,
            "time": timestamp,
            "sticker": raw.get("sticker") or None,
            "reply_to": raw.get("reply_to") or None,
        }
        by_id[mid] = row
        parsed.append(row)
    return by_id, parsed


def _extract_from_parsed(
    by_id: dict[str, dict],
    rows: list[dict],
    max_delay_seconds: int,
) -> tuple[ObservedReply, ...]:
    result = []
    for row in rows:
        if not row["sticker"] or not row["reply_to"]:
            continue
        parent = by_id.get(row["reply_to"])
        if not parent or not parent["sticker"]:
            continue
        if not parent["sender"] or not row["sender"]:
            # Unknown sender is NOT proof of a cross-user reply.
            continue
        if parent["sender"] == row["sender"]:
            continue
        try:
            delay = (row["time"] - parent["time"]).total_seconds()
        except TypeError as exc:
            raise ValueError("incompatible timestamp timezones") from exc
        if not 0 <= delay <= max_delay_seconds:
            continue
        result.append(ObservedReply(
            source_sticker=parent["sticker"],
            reply_sticker=row["sticker"],
            reply_sender=row["sender"],
            timestamp=row["time"],
            delay_seconds=delay,
        ))
    return tuple(sorted(result, key=lambda x: (
        x.timestamp, x.source_sticker, x.reply_sticker, x.reply_sender,
    )))


def extract_direct_sticker_replies(
    messages: Any, *, max_delay_seconds: int = 3600,
) -> tuple[ObservedReply, ...]:
    """Only exact linked, cross-user, non-future replies within a fixed window."""
    if type(max_delay_seconds) is not int or not 0 < max_delay_seconds <= 86400:
        raise ValueError("invalid response time window")
    by_id, rows = _indexed_messages(messages)
    return _extract_from_parsed(by_id, rows, max_delay_seconds)


def evaluate_temporal_replies(
    messages: Any, *, max_delay_seconds: int = 3600,
    min_events: int = 20,
) -> dict:
    """Rank only pre-cutoff sticker IDs; unknown future labels count as misses.

    This is a public behavior-proxy diagnostic with chronological train/eval
    in ONE conversation file. It is not conversation-disjoint or a humor grade.
    """
    if type(min_events) is not int or min_events < 4:
        raise ValueError("min_events must be at least four")
    if type(max_delay_seconds) is not int or not 0 < max_delay_seconds <= 86400:
        raise ValueError("invalid response time window")
    by_id, rows = _indexed_messages(messages)
    events = _extract_from_parsed(by_id, rows, max_delay_seconds)
    summary = {
        "status": "insufficient_events",
        "eligible_reply_pairs": len(events),
        "time_window_seconds": max_delay_seconds,
        "human_humor_grades": 0,
        "observed_behavior_not_quality_grade": True,
        "production_eligible": False,
    }
    if len(events) < min_events:
        return summary

    cutoff = events[floor(len(events) * .8) - 1].timestamp
    train = [event for event in events if event.timestamp <= cutoff]
    evaluation = [event for event in events if event.timestamp > cutoff]
    if not train or not evaluation:
        return summary

    # Never construct inventory from media first observed in the future.
    prior_rows = [row for row in rows if row["time"] <= cutoff]
    use_freq = Counter(row["sticker"] for row in prior_rows if row["sticker"])
    reply_freq = Counter(event.reply_sticker for event in train)
    source_freq: dict[str, Counter] = defaultdict(Counter)
    sender_freq: dict[str, Counter] = defaultdict(Counter)
    for event in train:
        source_freq[event.source_sticker][event.reply_sticker] += 1
        sender_freq[event.reply_sender][event.reply_sticker] += 1
    inventory = sorted(use_freq)
    known = sum(event.reply_sticker in use_freq for event in evaluation)
    if not inventory:
        return summary

    modes = ("usage_frequency", "reply_frequency", "source_transition",
             "sender_frequency", "echo_source")
    counts = {mode: {"hits_at_1": 0, "hits_at_3": 0,
                     "hits_at_10": 0, "rr_sum": 0.0} for mode in modes}
    for event in evaluation:
        for mode in modes:
            src_counts = source_freq[event.source_sticker]
            own_counts = sender_freq[event.reply_sender]
            if mode == "usage_frequency":
                rank = sorted(inventory, key=lambda s: (-use_freq[s], s))
            elif mode == "reply_frequency":
                rank = sorted(inventory, key=lambda s: (
                    -reply_freq[s], -use_freq[s], s,
                ))
            elif mode == "source_transition":
                rank = sorted(inventory, key=lambda s: (
                    -src_counts[s], -reply_freq[s], -use_freq[s], s,
                ))
            elif mode == "sender_frequency":
                rank = sorted(inventory, key=lambda s: (
                    -own_counts[s], -reply_freq[s], -use_freq[s], s,
                ))
            else:
                rank = sorted(inventory, key=lambda s: (
                    s != event.source_sticker, -reply_freq[s], -use_freq[s], s,
                ))
            if event.reply_sticker not in use_freq:
                continue
            pos = rank.index(event.reply_sticker) + 1
            counts[mode]["hits_at_1"] += pos <= 1
            counts[mode]["hits_at_3"] += pos <= 3
            counts[mode]["hits_at_10"] += pos <= 10
            counts[mode]["rr_sum"] += 1 / pos

    n = len(evaluation)
    scores = {}
    for mode, c in counts.items():
        scores[mode] = {
            f"hits_at_{k}": c[f"hits_at_{k}"] for k in (1, 3, 10)
        }
        scores[mode].update({
            f"recall_at_{k}": round(c[f"hits_at_{k}"] / n, 6)
            for k in (1, 3, 10)
        })
        scores[mode]["mean_reciprocal_rank"] = round(c["rr_sum"] / n, 6)
    return {
        **summary,
        "status": "evaluated",
        "train_pairs": len(train),
        "eval_pairs": n,
        "candidate_inventory_size": len(inventory),
        "target_known_in_training_inventory": known,
        "target_unseen_in_training_inventory": n - known,
        # Explicitly bound any recall@K achieved by ID-only, pre-cutoff candidates.
        "max_possible_inventory_recall": round(known / n, 6),
        "source_seen_in_training": sum(
            event.source_sticker in source_freq for event in evaluation
        ),
        "rankers": scores,
        "evaluation_split": "chronological first 80% of eligible replies",
        "inventory_policy": "stickers in source file no later than train cutoff",
    }
