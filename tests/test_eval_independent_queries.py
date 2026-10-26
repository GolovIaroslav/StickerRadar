"""A frozen independent query study is evaluated without oracle target injection."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.eval_independent_queries import evaluate, grouped, validate_freeze


def frozen_fixture():
    private = {"rows": [
        {"blind_code": f"M-{i:03d}-abcd", "id": i,
         "private_category": "gif" if i > 24 else "static_ocr"}
        for i in range(1, 33)
    ]}
    rows = [
        {"reviewer": person, "lang": lang, "query": f"query-{person}-{lang}-{i}",
         "target_id": i, "blind_code": f"M-{i:03d}-abcd",
         "stratum": "gif" if i > 24 else "static_ocr"}
        for person in ("A", "B") for lang in ("ru", "en")
        for i in range(1, 33)
    ]
    frozen = {
        "study": "independent-image-elicited-queries-v1",
        "status": "FROZEN_SELF_REPORTED_HUMAN_QUERIES_NOT_VERIFIED",
        "query_rows": rows,
    }
    return frozen, private


def test_validate_exact_128_identities_and_snapshot_media():
    frozen, private = frozen_fixture()
    assert len(validate_freeze(frozen, private)) == 128


@pytest.mark.parametrize("kind", ["missing", "duplicate", "target", "query", "media", "lang", "status"])
def test_validate_rejects_tampered_frozen_manifest(kind):
    frozen, private = frozen_fixture()
    if kind == "missing":
        frozen["query_rows"].pop()
    if kind == "duplicate":
        frozen["query_rows"][0] = frozen["query_rows"][1].copy()
    if kind == "target":
        frozen["query_rows"][0]["target_id"] = 999
    if kind == "query":
        frozen["query_rows"][0]["query"] = " "
    if kind == "media":
        frozen["query_rows"][0]["blind_code"] = "M-WRONG"
    if kind == "lang":
        frozen["query_rows"][0]["lang"] = "de"
    if kind == "status":
        frozen["status"] = "ASSISTANT_AUTHORED"
    with pytest.raises(ValueError):
        validate_freeze(frozen, private)


def hit(mid, pack=None):
    return SimpleNamespace(media_id=mid, set_short_name=pack or f"pack-{mid}")


def test_evaluate_retrieval_is_from_model_no_oracle_insertion():
    rows = [
        {"reviewer": "A", "lang": "en", "query": "put text in image",
         "target_id": 99, "blind_code": "M-001-abcd", "stratum": "static_ocr"},
        {"reviewer": "B", "lang": "ru", "query": "нужное изображение",
         "target_id": 99, "blind_code": "M-001-abcd", "stratum": "static_ocr"},
    ]
    captured = []
    def original(query, *, top_k, media_kind, active_only):
        assert top_k == 50 and media_kind is None and active_only
        captured.append(("original", query))
        return [hit(mid) for mid in range(1, 51)]

    def text_only(query, *, top_k, media_kind, active_only):
        assert top_k == 100 and media_kind is None and active_only
        captured.append(("secondary", query))
        return [hit(99), hit(77)]
    found = evaluate(
        rows, original, text_only, {"put text in image": 0.1}, {1: "sticker"}
    )
    assert len(found) == 2
    assert found[0]["baseline_rank"] is None
    assert found[0]["rescue_rank"] == 11
    assert found[0]["baseline_top50"][:10] == found[0]["rescue_top50"][:10]
    assert found[0]["routed"] is True
    assert found[1]["routed"] is False
    assert found[1]["rescue_rank"] is None
    assert captured == [
        ("original", "put text in image"), ("secondary", "put text in image"),
        ("original", "нужное изображение"),
    ]
    groups = grouped(found)
    assert groups["all"]["baseline"]["hits"]["@30"] == 0
    assert groups["all"]["rescue"]["hits"]["@30"] == 1
    assert groups["lang_ru"]["rank_changes"] == 0
    assert groups["lang_en"]["rank_changes"] == 1


def test_no_rescue_when_first_result_is_gif():
    row = {"reviewer": "A", "lang": "en", "query": "funny cartoon",
           "target_id": 9, "blind_code": "M-001-abcd", "stratum": "gif"}
    def original(_query, **_kwargs):
        return [hit(1), hit(2)]
    def text_only(_query, **_kwargs):
        raise AssertionError("GIF first must never trigger text-only lane")
    result = evaluate([row], original, text_only, {"funny cartoon": .99}, {1: "gif"})
    assert result[0]["routed"] is False
    assert result[0]["baseline_top50"] == result[0]["rescue_top50"]
