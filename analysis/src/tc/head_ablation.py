"""Head-ablation helpers for the causal step (experiment 027, step 4).

Pure, model-free math: zero a head's block in a concatenated attention output,
rank/logit deltas of an ablated run, bootstrap CI and Benjamini-Hochberg.
The torch/hook driver lives in ``scripts/run_head_ablation.py``.

Protocol: ``../experiment-027-addendum4-2026-12-01-causal-ablation.md``.
"""

from __future__ import annotations

import numpy as np


def head_bounds(head: int, head_dim: int) -> tuple[int, int]:
    return head * head_dim, (head + 1) * head_dim


def zero_heads(array, heads, head_dim: int) -> np.ndarray:
    """Return a copy with the given head blocks zeroed along the last axis."""
    out = np.array(array, dtype=np.float64, copy=True)
    for h in heads:
        s, e = head_bounds(h, head_dim)
        out[..., s:e] = 0.0
    return out


def rank_of(logits, token_id: int) -> int:
    """1-based rank of ``token_id`` in descending logits."""
    logits = np.asarray(logits, dtype=np.float64)
    return int(np.sum(logits > logits[token_id])) + 1


def delta_metrics(base_logits, abl_logits, token_id: int) -> dict:
    base = np.asarray(base_logits, dtype=np.float64)
    abl = np.asarray(abl_logits, dtype=np.float64)
    return {
        "delta_logit": float(abl[token_id] - base[token_id]),
        "rank_base": rank_of(base, token_id),
        "rank_abl": rank_of(abl, token_id),
        "delta_rank": rank_of(abl, token_id) - rank_of(base, token_id),
        "top1_base": int(np.argmax(base)),
        "top1_abl": int(np.argmax(abl)),
        "top1_flip": bool(np.argmax(base) != np.argmax(abl)),
    }


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, size=v.size, replace=True).mean()
                      for _ in range(n_boot)])
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def benjamini_hochberg(pvals, q: float = 0.1) -> list[bool]:
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    thresholds = q * np.arange(1, n + 1) / n
    below = ranked <= thresholds
    reject = np.zeros(n, dtype=bool)
    if np.any(below):
        kmax = int(np.max(np.where(below)[0]))
        reject[order[:kmax + 1]] = True
    return reject.tolist()
