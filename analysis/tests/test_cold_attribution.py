"""Offline tests for cold-attribution helpers (experiment 027, step 7)."""

import numpy as np

from tc.cold_attribution import argmax_abs, p_of


def test_p_of_sums_and_order():
    logits = np.asarray([0.0, 10.0, 0.0])
    assert p_of(logits, 1) > 0.99
    assert p_of(logits, 0) < p_of(logits, 1)


def test_argmax_abs():
    assert argmax_abs([0.1, -3.0, 2.0]) == 1
    assert argmax_abs([5.0, 1.0, 0.0]) == 0


def test_softmax_full_and_specificity():
    import numpy as np
    from tc.cold_attribution import softmax_full, specificity
    p = softmax_full(np.asarray([0.0, 0.0, 0.0]))
    assert np.allclose(p.sum(), 1.0)
    assert np.isclose(specificity(-0.1, 0.5), -0.2)
    assert np.isnan(specificity(0.1, 0.0))
