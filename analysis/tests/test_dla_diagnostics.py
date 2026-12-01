"""Offline tests for DLA-diagnostics helpers (experiment 027, step 5)."""

import numpy as np

from tc.dla_diagnostics import mlp_dla, shrink_ratio, sign_agreement


def test_shrink_ratio():
    assert np.isclose(shrink_ratio(4.0, 1.0), 0.25)
    assert np.isnan(shrink_ratio(0.0, 1.0))


def test_sign_agreement():
    a = [1.0, -2.0, 3.0, 0.0]
    b = [1.0, -1.0, -3.0, 5.0]
    # entries: +/+ ok, -/- ok, +/- no; zero skipped -> 2/3
    assert np.isclose(sign_agreement(a, b), 2.0 / 3.0)


def test_mlp_dla_dot():
    out = np.asarray([1.0, 2.0, 3.0])
    u = np.asarray([1.0, 1.0, 1.0])
    assert np.isclose(mlp_dla(out, u), 6.0)
