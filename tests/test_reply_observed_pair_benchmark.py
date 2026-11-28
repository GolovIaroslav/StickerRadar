"""Observed public sticker replies are weak behavioral labels, not humor grades."""
from datetime import datetime, timedelta

import pytest

from scripts.reply_observed_pair_benchmark import (
    evaluate_temporal_replies,
    extract_direct_sticker_replies,
)


def msg(mid, when, sender, sticker=None, reply_to=None, text=None):
    return {
        "message_id": mid, "datetime": when.isoformat(),
        "from_id": sender, "reply_to": reply_to,
        "sticker": sticker, "text": text,
    }


def test_only_direct_cross_user_sticker_replies_within_hour():
    start = datetime(2025, 1, 1)
    rows = [
        msg("a", start, "alice", "SRC"),
        msg("b", start + timedelta(minutes=4), "bob", "REPLY", "a"),
        msg("c", start + timedelta(minutes=5), "alice", "SELF", "a"),
        msg("d", start + timedelta(hours=2), "bob", "TOO_LATE", "a"),
        msg("e", start + timedelta(minutes=7), "bob", "ORPHAN", "missing"),
        msg("f", start + timedelta(minutes=8), "alice", text="normal message"),
        msg("g", start + timedelta(minutes=9), "bob", "TO_TEXT", "f"),
        msg("h", start + timedelta(minutes=10), "bob", "TO_FUTURE", "i"),
        msg("i", start + timedelta(minutes=11), "alice", "LATER"),
    ]
    events = extract_direct_sticker_replies(rows)
    assert len(events) == 1
    assert events[0].source_sticker == "SRC"
    assert events[0].reply_sticker == "REPLY"
    assert events[0].reply_sender == "bob"
    assert events[0].delay_seconds == 240


def test_duplicate_message_ids_are_rejected():
    when = datetime(2025, 1, 1)
    with pytest.raises(ValueError, match="duplicate"):
        extract_direct_sticker_replies([
            msg("same", when, "a", "ONE"),
            msg("same", when, "b", "TWO"),
        ])


def test_invalid_message_rows_do_not_become_training_examples():
    when = datetime(2025, 1, 1)
    with pytest.raises(ValueError):
        extract_direct_sticker_replies([
            msg("one", when, "a", "S"),
            {"message_id": "two", "datetime": "not-a-date",
             "from_id": "b", "reply_to": "one", "sticker": "R"},
        ])


def synthetic_sequence(n=20):
    start = datetime(2025, 1, 1)
    rows = []
    for i in range(n):
        time = start + timedelta(minutes=i * 5)
        src = "A" if i % 2 == 0 else "B"
        dst = "X" if i % 2 == 0 else "Y"
        if i == n - 1:
            dst = "FUTURE_ONLY"
        rows.extend([
            msg(f"source-{i}", time, "friend", src),
            msg(f"reply-{i}", time + timedelta(minutes=1),
                "owner", dst, f"source-{i}"),
        ])
    return rows


def test_temporal_split_and_unseen_targets_count_as_misses():
    report = evaluate_temporal_replies(synthetic_sequence())
    assert report["status"] == "evaluated"
    assert report["eligible_reply_pairs"] == 20
    assert report["train_pairs"] == 16
    assert report["eval_pairs"] == 4
    assert report["target_known_in_training_inventory"] == 3
    assert report["target_unseen_in_training_inventory"] == 1
    assert report["source_seen_in_training"] == 4
    assert report["candidate_inventory_size"] == 4
    assert report["rankers"]["source_transition"]["hits_at_1"] == 3
    assert report["rankers"]["source_transition"]["recall_at_1"] == .75
    assert report["rankers"]["source_transition"]["hits_at_10"] == 3
    assert report["rankers"]["source_transition"]["recall_at_10"] == .75
    assert report["rankers"]["source_transition"]["mean_reciprocal_rank"] <= .75
    assert report["production_eligible"] is False
    assert report["human_humor_grades"] == 0


def test_future_inventory_never_enters_training():
    report = evaluate_temporal_replies(synthetic_sequence())
    assert report["target_unseen_in_training_inventory"] == 1
    assert report["rankers"]["source_transition"]["hits_at_10"] == 3


def test_tiny_sample_abstains_instead_of_reporting_spurious_accuracy():
    rows = synthetic_sequence(3)
    result = evaluate_temporal_replies(rows)
    assert result["status"] == "insufficient_events"
    assert result["eligible_reply_pairs"] == 3
    assert result["production_eligible"] is False
    assert "rankers" not in result


def test_row_order_does_not_change_timestamps_or_results():
    rows = synthetic_sequence()
    one = evaluate_temporal_replies(rows)
    two = evaluate_temporal_replies(list(reversed(rows)))
    assert one == two


def test_report_contains_only_aggregates_not_private_chat_identifiers():
    out = evaluate_temporal_replies(synthetic_sequence())
    serialized = str(out)
    assert "source-0" not in serialized
    assert "reply-0" not in serialized
    assert "friend" not in serialized
    assert "owner" not in serialized



def test_null_author_records_are_kept_but_not_counted_as_cross_user_evidence():
    t = datetime(2025, 1, 1)
    rows = [
        msg("missing-parent-author", t, None, "UNKNOWN_SOURCE"),
        msg("a", t + timedelta(minutes=1), "bob", "R1", "missing-parent-author"),
        msg("b", t + timedelta(minutes=2), "alice", "KNOWN_SOURCE"),
        msg("c", t + timedelta(minutes=3), None, "R2", "b"),
        msg("d", t + timedelta(minutes=4), "bob", "VALID", "b"),
    ]
    found = extract_direct_sticker_replies(rows)
    assert len(found) == 1
    assert found[0].reply_sticker == "VALID"



def test_historical_inventory_ceiling_explains_unseen_targets():
    result = evaluate_temporal_replies(synthetic_sequence())
    # Only 3 of 4 later reply stickers existed before the cutoff.
    # No ranker restricted to those IDs can exceed 75% recall.
    assert result["max_possible_inventory_recall"] == .75
    assert all(
        result["rankers"][name]["recall_at_10"] <= result["max_possible_inventory_recall"]
        for name in result["rankers"]
    )


def test_historical_inventory_ceiling_zero_when_all_test_stickers_are_new():
    rows = synthetic_sequence()
    for message in rows:
        if message["message_id"] in {f"reply-{i}" for i in range(16, 20)}:
            message["sticker"] = "NEW_ONLY_" + message["message_id"]
    result = evaluate_temporal_replies(rows)
    assert result["status"] == "evaluated"
    assert result["target_known_in_training_inventory"] == 0
    assert result["max_possible_inventory_recall"] == 0.0
    assert all(score["hits_at_10"] == 0 for score in result["rankers"].values())
