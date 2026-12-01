"""OV-circuit helpers for the attention-head line (experiment 027, step 2).

Pure, model-free math: recompute causal attention from Q/K, take a head's
residual contribution via its W_O block, and project it onto the unembedding
row of a target token (direct logit attribution).  The torch adapter that
slices real weights lives in ``scripts/run_ov_analysis.py``.

Protocol: ``../experiment-027-addendum3-2026-12-01-ov-analysis.md``.
"""

from __future__ import annotations

import numpy as np


def softmax(x, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_attention(q, k) -> np.ndarray:
    """Causal softmax attention from Q/K ``(T, d_h)``; returns ``(T, T)``."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    tq, dh = q.shape
    tk = k.shape[0]
    scores = q @ k.T / np.sqrt(dh)
    mask = np.triu(np.ones((tq, tk), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    return softmax(scores, axis=-1)


def head_residual(context, w_o_block) -> np.ndarray:
    """Residual contribution of one head: ``context (d_h) @ W_O block (d_h, d)``."""
    context = np.asarray(context, dtype=np.float64)
    w_o_block = np.asarray(w_o_block, dtype=np.float64)
    return context @ w_o_block


def logit_contribution(residual, u_t) -> float:
    """Direct logit attribution: ``residual (d) · u_t (d)``."""
    return float(np.asarray(residual, dtype=np.float64) @ np.asarray(u_t, dtype=np.float64))


def source_contribution(attn_row, values, src_positions, w_o_block, u_t) -> float:
    """Logit contribution routed from source positions through the OV circuit.

    ``attn_row (T,)`` is the attention of the query to all keys; ``values`` is
    ``(T, d_h)`` for the head's KV group; ``src_positions`` the token indices of
    the source (e.g. cue).
    """
    attn_row = np.asarray(attn_row, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    total = 0.0
    for p in src_positions:
        v = values[p]
        total += attn_row[p] * float((v @ w_o_block) @ u_t)
    return float(total)


def source_attention(attn_row, src_positions) -> float:
    attn_row = np.asarray(attn_row, dtype=np.float64)
    return float(sum(attn_row[p] for p in src_positions))


def percentile_rank(value, pool) -> float:
    """Fraction of ``pool`` strictly below ``value`` (0..1)."""
    pool = np.asarray(pool, dtype=np.float64)
    if pool.size == 0:
        return float("nan")
    return float(np.mean(pool < value))


def word_token_id(tokenizer, word: str) -> int:
    """Id of the token that a word becomes after a space (next-token form).

    The continuation token in context is space-prefixed (``" cold"``), not the
    bare word (``"cold"``); using the bare form silently measures the wrong
    token.  Mirrors ``run_copy_vs_compute.word_id``.
    """
    ids = tokenizer(" " + word, add_special_tokens=False)["input_ids"]
    return int(ids[0]) if ids else -1
