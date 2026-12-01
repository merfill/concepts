"""Head-level attention to relation cues (experiment 027).

Relation as an operation, not a direction: instead of difference vectors in
the residual stream, we look at which attention heads carry information from
the cue word / relation marker to the answer position.  Pure helpers are
model-free and tested offline; the model loop is in
``scripts/run_head_attention.py``.

Protocol: ``../experiment-027-2026-11-30-head-attention-relations.md``.
"""

from __future__ import annotations

import re

import numpy as np

from .controls import spearman


def find_spans(text: str, words) -> list[tuple[int, int]]:
    """Character spans of whole-word matches (case-insensitive)."""
    spans = []
    for word in words:
        for m in re.finditer(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE):
            spans.append(m.span())
    return spans


def positions_from_offsets(offsets, spans) -> list[int]:
    """Token indices whose character offsets overlap any of the spans."""
    positions = set()
    for i, (start, end) in enumerate(offsets):
        if start == end:  # special token
            continue
        for s, e in spans:
            if start < e and end > s:
                positions.add(i)
                break
    return sorted(positions)


def attention_to_positions(last_query, positions) -> np.ndarray:
    """Mean attention per head from the last query to a set of key positions.

    ``last_query`` is ``(n_heads, seq)``; returns ``(n_heads,)``.  Empty
    position sets give ``nan``.
    """
    last_query = np.asarray(last_query, dtype=np.float64)
    if not positions:
        return np.full(last_query.shape[0], np.nan)
    return last_query[:, positions].mean(axis=1)


def split_half_reliability(vectors, n_splits: int = 200, seed: int = 0) -> float:
    """Split-half Spearman reliability of per-item flattened profiles."""
    X = np.asarray(vectors, dtype=np.float64)
    n = X.shape[0]
    if n < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_splits):
        idx = rng.permutation(n)
        half = n // 2
        a = X[idx[:half]].mean(axis=0)
        b = X[idx[half:2 * half]].mean(axis=0)
        rho = spearman(a, b)
        if np.isfinite(rho):
            rhos.append(rho)
    return float(np.mean(rhos)) if rhos else float("nan")


def profile_distance(a, b) -> dict:
    """Distance between two flattened head profiles."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return {
        "euclid": float(np.linalg.norm(a - b)),
        "spearman": spearman(a, b),
        "one_minus_rho": 1.0 - spearman(a, b),
    }


def permutation_difference(group_a, group_b, n_perm: int = 1000, seed: int = 0) -> dict:
    """Permutation test for a difference between two groups of profiles."""
    A = np.asarray(group_a, dtype=np.float64)
    B = np.asarray(group_b, dtype=np.float64)
    observed = float(np.linalg.norm(A.mean(axis=0) - B.mean(axis=0)))
    pooled = np.vstack([A, B])
    n_a = A.shape[0]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        idx = rng.permutation(pooled.shape[0])
        null[k] = float(np.linalg.norm(
            pooled[idx[:n_a]].mean(axis=0) - pooled[idx[n_a:]].mean(axis=0)))
    p = (float(np.sum(null >= observed)) + 1.0) / (n_perm + 1.0)
    return {"observed": observed, "p": p, "null_mean": float(null.mean())}


def top_heads(profile, n_heads: int, topk: int = 5) -> list[dict]:
    """Top ``(layer, head)`` by a flattened ``(n_layers * n_heads,)`` profile."""
    profile = np.asarray(profile, dtype=np.float64)
    order = np.argsort(-profile)[:topk]
    return [{"layer": int(i // n_heads), "head": int(i % n_heads),
             "value": float(profile[i])} for i in order]


def topk_overlap(a, b, k: int = 5) -> float:
    """Jaccard overlap of the top-``k`` indices of two profiles."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ia = set(np.argsort(-a)[:k].tolist())
    ib = set(np.argsort(-b)[:k].tolist())
    union = ia | ib
    return float(len(ia & ib) / len(union)) if union else float("nan")


def interframe_agreement(profiles: dict, topk: int = 5) -> dict:
    """Agreement of per-frame delta profiles (step 1, paraphrase frames).

    ``profiles`` maps frame -> flattened ``(n_layers * n_heads,)`` vector.
    Returns the Spearman matrix over frames, its mean/min off-diagonal, and the
    analogous Jaccard overlap of top-``topk`` heads.
    """
    frames = list(profiles)
    vecs = {f: np.asarray(profiles[f], dtype=np.float64) for f in frames}
    n = len(frames)
    rho = np.full((n, n), np.nan)
    jac = np.full((n, n), np.nan)
    rhos, jacs = [], []
    for i in range(n):
        rho[i, i] = 1.0
        jac[i, i] = 1.0
        for j in range(i + 1, n):
            r = spearman(vecs[frames[i]], vecs[frames[j]])
            o = topk_overlap(vecs[frames[i]], vecs[frames[j]], topk)
            rho[i, j] = rho[j, i] = r
            jac[i, j] = jac[j, i] = o
            if np.isfinite(r):
                rhos.append(r)
            if np.isfinite(o):
                jacs.append(o)
    return {
        "frames": frames,
        "spearman": rho.tolist(),
        "jaccard": jac.tolist(),
        "mean_spearman": float(np.mean(rhos)) if rhos else float("nan"),
        "min_spearman": float(np.min(rhos)) if rhos else float("nan"),
        "mean_jaccard": float(np.mean(jacs)) if jacs else float("nan"),
        "min_jaccard": float(np.min(jacs)) if jacs else float("nan"),
    }


def head_curve(profiles: dict, layer: int, head: int, n_heads: int) -> dict:
    """Value of one ``(layer, head)`` across per-variant flattened profiles."""
    idx = layer * n_heads + head
    return {str(var): float(np.asarray(prof, dtype=np.float64)[idx])
            for var, prof in profiles.items()}
