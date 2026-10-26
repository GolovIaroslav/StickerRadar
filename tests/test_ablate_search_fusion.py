"""Contracts for the isolated in-memory fusion experiment."""
from types import SimpleNamespace

import pytest

from app import search
from scripts.ablate_search_fusion import CachedEncoder, make_variant, metrics, target_rank


def test_variant_compiles_without_overwriting_real_search():
    original = search.search
    for weight in (None, 0.25, 1.0):
        alternative = make_variant(search, weight)
        assert alternative is not original
        assert alternative.__code__.co_filename == "<ablation-only>"
        assert alternative.__code__.co_argcount == original.__code__.co_argcount
        assert search.search is original


def test_reject_undeclared_weights():
    with pytest.raises(ValueError, match="Unregistered"):
        make_variant(search, 0.7)


def test_single_positive_metrics_with_missing_target():
    result = metrics([1, 5, None, 30])
    assert result["hit@1"] == 1
    assert result["hit@5"] == 2
    assert result["hit@10"] == 2
    assert result["hit@30"] == 3
    assert result["mrr@50"] == round((1 + 1 / 5 + 1 / 30) / 4, 5)


def test_rank_and_encoder_cache():
    class Dummy:
        model_name = "test-model"
        def __init__(self):
            self.calls = 0
        def embed_text(self, text, **kwargs):
            self.calls += 1
            return text + repr(kwargs)

    obj = Dummy()
    cached = CachedEncoder(obj)
    assert cached.embed_text("one", is_query=True) == cached.embed_text("one", is_query=True)
    assert obj.calls == 1
    assert cached.misses == 1
    assert cached.model_name == "test-model"
    assert target_rank([SimpleNamespace(media_id=8), SimpleNamespace(media_id=9)], 9) == 2
    assert target_rank([SimpleNamespace(media_id=8)], 9) is None
