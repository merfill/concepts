"""Offline tests for OV-circuit helpers (experiment 027, step 2)."""

import numpy as np

from tc.ov_analysis import (
    causal_attention,
    head_residual,
    logit_contribution,
    percentile_rank,
    source_attention,
    source_contribution,
    softmax,
)


def test_softmax_sums_to_one():
    x = np.asarray([[1.0, 2.0, 3.0]])
    assert np.allclose(softmax(x).sum(axis=-1), 1.0)


def test_causal_attention_rows_sum_to_one_and_mask():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(4, 3))
    k = rng.normal(size=(4, 3))
    a = causal_attention(q, k)
    assert np.allclose(a.sum(axis=1), 1.0)
    # first row can only see position 0
    assert np.allclose(a[0], [1.0, 0.0, 0.0, 0.0])
    # strictly upper triangle is zero
    assert np.allclose(np.triu(a, k=1), 0.0)


def test_head_residual_and_logit():
    context = np.asarray([1.0, 0.0])
    w_o = np.asarray([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    residual = head_residual(context, w_o)
    assert np.allclose(residual, [1.0, 2.0, 3.0])
    u_t = np.asarray([1.0, 1.0, 1.0])
    assert np.isclose(logit_contribution(residual, u_t), 6.0)


def test_source_contribution_matches_manual():
    rng = np.random.default_rng(1)
    T, dh, d = 5, 3, 4
    values = rng.normal(size=(T, dh))
    w_o = rng.normal(size=(dh, d))
    u_t = rng.normal(size=d)
    attn_row = np.zeros(T)
    attn_row[2] = 0.3
    attn_row[4] = 0.7
    expected = sum(attn_row[p] * float((values[p] @ w_o) @ u_t) for p in [2, 4])
    got = source_contribution(attn_row, values, [2, 4], w_o, u_t)
    assert np.isclose(got, expected)
    assert np.isclose(source_attention(attn_row, [2, 4]), 1.0)


def test_percentile_rank():
    pool = np.asarray([0.0, 1.0, 2.0, 3.0])
    assert percentile_rank(2.0, pool) == 0.5
    assert percentile_rank(5.0, pool) == 1.0
    assert percentile_rank(-1.0, pool) == 0.0
