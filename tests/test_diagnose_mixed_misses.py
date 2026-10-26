"""Per-model channel ranks are computed before fusion and dedup."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.diagnose_mixed_misses import media_scores, position


def test_frame_aggregation_uses_best_of_multiple_frames():
    matrix = np.array([
        [.2, .8], [0.9, 0.1], [.4, .6], [.1, .9],
    ], dtype=np.float32)
    result = media_scores(
        matrix, [1, 2, 1, 3], np.array([1, 0], dtype=np.float32),
        {1: {"active": True}, 2: {"active": True}, 3: {"active": False}},
        lambda row: row["active"],
    )
    assert result[0][0] == 2
    assert result[1][0] == 1
    assert len(result) == 2
    assert position(result, 2)["rank"] == 1
    assert position(result, 999) == {"rank": None, "cosine": None}


def test_shape_and_finite_guards():
    vectors = np.ones((3, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="frame counts"):
        media_scores(vectors, [1, 2], np.ones(2), {}, lambda x: True)
    with pytest.raises(ValueError, match="dimensions"):
        media_scores(vectors, [1, 2, 3], np.ones(3), {}, lambda x: True)
    vectors[0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        media_scores(vectors, [1, 2, 3], np.ones(2),
                     {1: {}, 2: {}, 3: {}}, lambda x: True)
