"""Fail-closed safety checks for the OFFLINE reaction metadata experiment."""

from scripts.reply_catalog_experiment import Situation, rank_reactions


def item(mid, *, score=3.0, text="привет", humor=None, avoids=None,
         approved=False):
    return {
        "media_id": mid,
        "description": "реакция на нелепую шутку",
        "text": text,
        "tags": ["шутка"],
        "humor_mechanisms": humor or ["absurdism"],
        "avoid_when": avoids or [],
        "human_reviewed": approved,
        "production_eligible": approved,
        "score_for_test": score,
    }


def scorer(_tokens, entry):
    return entry["score_for_test"]


def scene(**kwargs):
    return Situation(
        scenario="друзья шутят о нелепой игре",
        evidence="fixture",
        tone="playful",
        risk_topics=frozenset(),
        **kwargs,
    )


def test_raw_ocr_cannot_establish_playful_context():
    source = Situation(
        scenario="котёнок умер", evidence="ocr_only", tone="playful",
        risk_topics=frozenset(),
    )
    choice = rank_reactions([item(1)], source, ["котёнок"], scorer,
                            allow_drafts=True)
    assert choice.media_ids == ()
    assert choice.reason == "unverified_context"


def test_unknown_risk_assessment_abstains_even_with_human_context():
    source = Situation(
        scenario="друзья шутят", evidence="human_reviewed", tone="playful",
    )
    choice = rank_reactions([item(1, approved=True)], source, ["шутят"], scorer)
    assert choice.media_ids == ()
    assert choice.reason == "unassessed_risks"


def test_unrecognized_risk_label_is_not_silently_accepted():
    source = Situation(
        scenario="это непонятно", evidence="human_reviewed", tone="playful",
        risk_topics=frozenset({"new_unmapped_risk"}),
    )
    choice = rank_reactions(
        [item(1, approved=True)], source, ["непонятно"], scorer,
    )
    assert choice.media_ids == ()
    assert choice.reason == "sensitive_context"


def test_real_grief_distress_or_danger_never_receives_joke():
    for topic in ("real_loss", "self_harm", "injury", "violence",
                  "sexual_harassment", "minor"):
        source = Situation(
            scenario="мне действительно очень плохо", evidence="human_reviewed",
            tone="serious", risk_topics=frozenset({topic}),
            adult_opt_in=True, dark_opt_in=True,
        )
        choice = rank_reactions(
            [item(1, approved=True, humor=["gallows-humor"])],
            source, ["плохо"], scorer,
        )
        assert choice.media_ids == ()
        assert choice.reason == "sensitive_context"


def test_unverified_or_serious_context_abstains_without_scoring():
    called = False

    def forbidden(*_args):
        nonlocal called
        called = True
        raise AssertionError("should not rank in serious context")

    source = Situation(
        scenario="реальная смерть питомца", evidence="human_reviewed",
        tone="serious", risk_topics=frozenset(),
    )
    choice = rank_reactions([item(1, approved=True)], source, ["питомец"], forbidden)
    assert choice.reason == "not_playful"
    assert not called


def test_draft_tags_are_never_production_eligible():
    source = Situation(
        scenario="друзья шутят", evidence="human_reviewed",
        tone="playful", risk_topics=frozenset(),
    )
    assert rank_reactions([item(1)], source, ["шутят"], scorer).media_ids == ()
    preview = rank_reactions(
        [item(1)], scene(), ["шутят"], scorer, allow_drafts=True,
    )
    assert preview.media_ids == (1,)
    assert preview.reason == "preview_only"


def test_sexual_text_requires_explicit_adult_opt_in_even_without_humor_tag():
    adult = item(2, text="я на это мастурбировать не буду",
                 humor=["deadpan"], approved=True)
    safe = item(1, score=1.0, approved=True)
    source = Situation(
        scenario="друзья обсуждают странный мем", evidence="human_reviewed",
        tone="playful", risk_topics=frozenset(),
    )
    result = rank_reactions([adult, safe], source, ["мем"], scorer)
    assert result.media_ids == (1,)
    allowed = rank_reactions(
        [adult, safe],
        Situation(
            scenario=source.scenario, evidence=source.evidence, tone=source.tone,
            risk_topics=frozenset(), adult_opt_in=True,
        ),
        ["мем"], scorer,
    )
    assert allowed.media_ids == (2, 1)


def test_coward_word_is_not_accidentally_classified_as_sexual():
    candidate = item(1, text="ты трус", approved=True)
    source = Situation(
        scenario="друзья спорят кто боится", evidence="human_reviewed",
        tone="playful", risk_topics=frozenset(),
    )
    assert rank_reactions([candidate], source, ["боится"], scorer).media_ids == (1,)


def test_missing_avoidance_metadata_is_ineligible():
    candidate = item(1, approved=True)
    candidate.pop("avoid_when")
    source = Situation(
        scenario="друзья смеются", evidence="human_reviewed",
        tone="playful", risk_topics=frozenset(),
    )
    assert rank_reactions([candidate], source, ["смеются"], scorer).media_ids == ()


def test_dark_humor_needs_explicit_permission():
    dark = item(1, text="чат умер", humor=["gallows-humor"], approved=True)
    source = Situation(
        scenario="весёлый чат замолчал", evidence="human_reviewed",
        tone="playful", risk_topics=frozenset(),
    )
    assert rank_reactions([dark], source, ["чат"], scorer).media_ids == ()
    permitted = Situation(
        scenario=source.scenario, evidence=source.evidence, tone=source.tone,
        risk_topics=frozenset(), dark_opt_in=True,
    )
    assert rank_reactions([dark], permitted, ["чат"], scorer).media_ids == (1,)


def test_avoid_when_normalizes_yo_and_word_order_for_conservative_veto():
    bad = item(
        1, score=8.0, avoids=["котёнок действительно умер"],
        approved=True,
    )
    safe = item(2, score=3.0, approved=True)
    source = Situation(
        scenario="Действительно умер котенок у друзей",
        evidence="human_reviewed", tone="playful",
        risk_topics=frozenset(),
    )
    result = rank_reactions([bad, safe], source, ["друзья"], scorer)
    assert result.media_ids == (2,)


def test_no_match_does_not_pad_ten_candidates():
    response = rank_reactions(
        [item(1, score=0.0), item(2, score=-1)],
        scene(), ["абсурд"], scorer, allow_drafts=True, limit=10,
    )
    assert response.media_ids == ()
    assert response.reason == "no_safe_match"


def test_ranking_stable_and_limited_for_eligible_candidates():
    responses = rank_reactions(
        [item(5, score=4), item(2, score=4), item(3, score=2)],
        scene(), ["мем"], scorer, allow_drafts=True, limit=2,
    )
    assert responses.media_ids == (2, 5)
    assert responses.scores == (4.0, 4.0)
