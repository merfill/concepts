"""Offline tests for activation-patching helpers (experiment 027, step 6)."""

import numpy as np

from tc.activation_patching import commit_layer, rank_of, recovery


def test_rank_of():
    assert rank_of(np.asarray([0.1, 0.9, 0.5]), 1) == 1
    assert rank_of(np.asarray([0.1, 0.9, 0.5]), 0) == 3


def test_commit_layer_first_topk():
    assert commit_layer([50, 20, 8, 3, 1], threshold=3) == 3
    assert commit_layer([50, 20, 8], threshold=3) is None


def test_recovery():
    assert np.isclose(recovery(1.0, 0.0, 1.0), 1.0)   # patched -> base
    assert np.isclose(recovery(1.0, 0.0, 0.0), 0.0)   # patched -> cf
    assert np.isclose(recovery(1.0, 0.0, 0.5), 0.5)
    assert np.isnan(recovery(1.0, 1.0, 0.5))
