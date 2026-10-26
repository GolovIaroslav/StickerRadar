"""Numeric contract checks for local image embedding parity evaluator."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.eval_image_encoder_parity import compare


def test_same_normalized_vector_gives_parity():
    a = np.zeros(768, dtype=np.float32)
    a[0] = 1.0
    result = compare(a, a)
    assert result["cosine"] == 1
    assert result["max_abs_error"] == 0
    assert result["stored_norm"] == 1
    assert result["fresh_norm"] == 1


def test_orthogonal_vector_detected():
    a = np.zeros(768, dtype=np.float32)
    b = np.zeros(768, dtype=np.float32)
    a[0] = b[1] = 1.0
    assert compare(a, b)["cosine"] == 0


@pytest.mark.parametrize("mode", ["bad_shape", "nan", "zero"])
def test_invalid_vectors_rejected(mode):
    a = np.ones(768, dtype=np.float32)
    if mode == "bad_shape":
        a = a[:-1]
    elif mode == "nan":
        a[0] = np.nan
    elif mode == "zero":
        a[:] = 0
    with pytest.raises(ValueError):
        compare(a, np.ones(768, dtype=np.float32))
