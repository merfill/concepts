"""Offline tests for head-ablation helpers (experiment 027, step 4)."""

import numpy as np

from tc.head_ablation import (
    benjamini_hochberg,
    bootstrap_ci,
    delta_metrics,
    head_bounds,
    rank_of,
    zero_heads,
)


def test_head_bounds():
    assert head_bounds(0, 4) == (0, 4)
    assert head_bounds(2, 4) == (8, 12)


def test_zero_heads_block_only():
    x = np.ones((2, 8))
    out = zero_heads(x, [1], head_dim=4)
    assert np.allclose(out[:, 4:8], 0.0)
    assert np.allclose(out[:, 0:4], 1.0)
    # original untouched
    assert np.allclose(x, 1.0)


def test_rank_of():
    logits = np.asarray([1.0, 5.0, 3.0])
    assert rank_of(logits, 1) == 1
    assert rank_of(logits, 2) == 2
    assert rank_of(logits, 0) == 3


def test_delta_metrics_sign_and_rank():
    base = np.asarray([0.0, 5.0, 1.0])
    abl = np.asarray([0.0, 2.0, 4.0])
    m = delta_metrics(base, abl, token_id=1)
    assert np.isclose(m["delta_logit"], -3.0)
    assert m["rank_base"] == 1 and m["rank_abl"] == 2
    assert m["delta_rank"] == 1


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    v = rng.normal(loc=1.0, scale=0.1, size=50)
    lo, hi = bootstrap_ci(v, n_boot=500, seed=0)
    assert lo < v.mean() < hi


def test_bh_monotone():
    p = [0.001, 0.02, 0.04, 0.5, 0.9]
    reject = benjamini_hochberg(p, q=0.1)
    assert reject[0] is True
    # rejections are a prefix of the sorted order
    assert all(reject[i] or not reject[j] for i in range(len(p))
               for j in range(i + 1, len(p)))
