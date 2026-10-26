"""Bounded rank fusion and metric contracts for EN->RU translation A/B."""
from types import SimpleNamespace

import pytest

from scripts.eval_translation_expansion import merge_ranked, summarize


def hit(media_id, pack):
    return SimpleNamespace(media_id=media_id, set_short_name=pack)


def test_identical_lists_remain_in_original_order():
    left = [hit(1, "pack-a"), hit(2, "pack-a"), hit(3, "pack-b")]
    merged = merge_ranked(left, left, translated_weight=1.0)
    assert [x.media_id for x in merged] == [1, 2, 3]


def test_ranking_uses_both_lists_and_pack_cap():
    original = [hit(1, "pack-a"), hit(2, "pack-a"), hit(3, "pack-b")]
    translated = [hit(4, "pack-a"), hit(4, "pack-a"), hit(5, "pack-a")]
    # Duplicates are not expected in actual search, but must not corrupt the result.
    output = merge_ranked(original, translated, translated_weight=1.0,
                          cap_per_pack=2)
    ids = [x.media_id for x in output]
    assert len(ids) == len(set(ids))
    assert len([x for x in output if x.set_short_name == "pack-a"]) == 2
    assert 3 in ids


def test_translation_rescues_missing_document():
    original = [hit(1, "a"), hit(2, "b")]
    translated = [hit(3, "c"), hit(2, "b")]
    merged = merge_ranked(original, translated, translated_weight=1.0)
    assert any(x.media_id == 3 for x in merged)
    assert [x.media_id for x in merge_ranked(original, translated,
                                             translated_weight=0.5, top_k=1)] == [2]


@pytest.mark.parametrize("weight", [0, -1])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError):
        merge_ranked([], [], translated_weight=weight)


def test_summary_counts_gain_loss_and_mrr():
    cases = [
        {"id": 10, "ranks": {"original": None, "translated": 1}},
        {"id": 11, "ranks": {"original": 2, "translated": None}},
    ]
    stats = summarize(cases, ("original", "translated"))
    assert stats["translated"]["hit@1"] == 1
    assert stats["translated"]["hit@5"] == 1
    assert stats["translated"]["new_top10_hits"] == 1
    assert stats["translated"]["lost_top10_hits"] == 1
    assert stats["translated"]["changed_ranks"] == 2


def test_active_media_filter_in_default_mixed_mode():
    import sqlite3

    from scripts.eval_translation_expansion import active_media_ids

    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE media_items(id INTEGER, media_kind TEXT, is_installed INTEGER,"
        " is_favorite INTEGER, is_recent INTEGER, is_saved_gif INTEGER)"
    )
    db.executemany(
        "INSERT INTO media_items VALUES (?, ?, ?, ?, ?, ?)",
        [
            (1, "sticker", 1, 0, 0, 0),
            (2, "sticker", 0, 0, 0, 0),
            (3, "sticker", 0, 1, 0, 0),
            (4, "gif", 0, 0, 0, 1),
            (5, "gif", 0, 0, 0, 0),
        ],
    )
    assert active_media_ids(db, "sticker") == {1, 3}
    assert active_media_ids(db, "gif") == {4}
    assert active_media_ids(db, "mixed") == {1, 3, 4}
    with pytest.raises(ValueError):
        active_media_ids(db, "file")
