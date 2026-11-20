"""Official DSTC10-MOD Task 2 structure, NOT user reply quality."""
import copy

import pytest

from scripts.reply_external_benchmark import (
    public_dstc10_task2_inputs,
    score_dstc10_task2_rankings,
)


def official_case():
    # Adapted from lizekang/DSTC10-MOD/data/README.md public example.
    return {
        "history": [
            {"speaker_id": "[speaker1]", "emotion_id": 5,
             "img_id": "030", "txt": "今天冒雨上班！！！！"},
            {"speaker_id": "[speaker2]", "img_id": "107",
             "txt": "哈哈～我今天休～～"},
            {"speaker_id": "[speaker1]", "txt": "明天什么班？"},
        ],
        "candidate": {
            "speaker_id": "[speaker1]",
            "set": ["013", "023", "040", "044", "097", "110",
                    "136", "179", "196", "202", "265"],
        },
        "answer": {"speaker_id": "[speaker1]", "img_id": "196"},
    }


def test_ranker_view_preserves_leading_zeros_and_hides_ground_truth():
    source = official_case()
    copy_before = copy.deepcopy(source)
    public = public_dstc10_task2_inputs([source])
    assert len(public) == 1
    view = public[0]
    assert view.case_index == 0
    assert view.candidate_ids[0] == "013"
    assert view.history[0]["img_id"] == "030"
    assert not hasattr(view, "answer")
    assert "answer" not in str(view)
    assert source == copy_before


def test_official_example_mrr_map_and_hit_metrics():
    cases = [official_case(), official_case()]
    rankings = {0: ["023", "196", "013"], 1: ["196", "013"]}
    stats = score_dstc10_task2_rankings(cases, rankings)
    assert stats["cases"] == 2
    assert stats["hits_at_1"] == 1
    assert stats["hits_at_3"] == 2
    assert stats["recall_at_1"] == .5
    assert stats["recall_at_3"] == 1
    # Single ground truth per case -> Average Precision = Reciprocal Rank.
    assert stats["map"] == stats["mrr"] == .75
    assert stats["abstained"] == 0
    assert stats["candidate_pool_sizes"] == [11, 11]
    assert stats["not_a_human_quality_evaluation"] is True
    assert stats["production_eligible"] is False


def test_abstention_counts_as_miss_not_removed_from_denominator():
    data = [official_case(), official_case()]
    stats = score_dstc10_task2_rankings(data, {0: [], 1: ["196"]})
    assert stats["cases"] == 2
    assert stats["abstained"] == 1
    assert stats["recall_at_1"] == .5
    assert stats["map"] == .5


@pytest.mark.parametrize("alter", [
    lambda d: d.pop("answer"),
    lambda d: d["answer"].update({"img_id": "999"}),
    lambda d: d["candidate"].update({"set": ["196", "196"]}),
    lambda d: d["candidate"].update({"set": [196, "013"]}),
    lambda d: d["candidate"].update({"set": []}),
    lambda d: d["candidate"].update({"speaker_id": "[speaker2]"}),
    lambda d: d.update({"history": "not a conversation"}),
    lambda d: d["history"][0].update({"txt": 7}),
])
def test_invalid_official_cases_fail_closed(alter):
    case = official_case()
    alter(case)
    with pytest.raises(ValueError):
        public_dstc10_task2_inputs([case])


@pytest.mark.parametrize("rankings", [
    {},
    {0: ["196", "196"]},
    {0: ["not-a-candidate"]},
    {0: [196]},
    {0: ["196"], 1: []},
    {0: None},
    {0: "196"},
])
def test_invalid_rankings_rejected(rankings):
    with pytest.raises(ValueError):
        score_dstc10_task2_rankings([official_case()], rankings)


def test_provenance_and_conversation_target_text_not_misrepresented():
    view = public_dstc10_task2_inputs([official_case()])[0]
    # Official Task 2 is sticker retrieval given conversation AND the
    # already proposed text reply. It is not autonomous sticker-only reply.
    assert view.history[-1]["txt"] == "明天什么班？"
    assert view.target_reply_text_is_in_history is True
    assert view.has_independently_verified_humor is False



def test_validation_split_keeps_all_turns_of_a_conversation_together():
    from scripts.reply_external_benchmark import (
        split_dstc10_by_opening,
    )

    cases = []
    for i in range(35):
        record = official_case()
        record["history"][0]["txt"] = f"Conversation {i} starts here"
        cases.append(record)
        sibling = copy.deepcopy(record)
        sibling["history"][-1]["txt"] = f"Different later reply {i}"
        cases.append(sibling)
    train, heldout = split_dstc10_by_opening(cases)
    assert len(train) + len(heldout) == len(cases)
    assert train and heldout
    for i in range(35):
        a = cases[2 * i]
        b = cases[2 * i + 1]
        assert (a in train) == (b in train)
        assert (a in heldout) == (b in heldout)
    assert split_dstc10_by_opening(cases) == (train, heldout)


@pytest.mark.parametrize("kwargs", [
    {"modulus": True},
    {"modulus": 1},
    {"modulus": 0},
    {"modulus": 5, "remainder": 5},
    {"modulus": 5, "remainder": -1},
    {"modulus": 5, "remainder": True},
])
def test_group_split_configuration_fails_closed(kwargs):
    from scripts.reply_external_benchmark import split_dstc10_by_opening

    with pytest.raises(ValueError):
        split_dstc10_by_opening([official_case()], **kwargs)


def test_group_split_requires_two_earlier_turns():
    from scripts.reply_external_benchmark import split_dstc10_by_opening

    bad = official_case()
    bad["history"] = bad["history"][:1]
    with pytest.raises(ValueError):
        split_dstc10_by_opening([bad])


def test_group_split_refuses_undefined_empty_group_partition():
    from scripts.reply_external_benchmark import split_dstc10_by_opening

    with pytest.raises(ValueError):
        split_dstc10_by_opening([official_case(), official_case()])
