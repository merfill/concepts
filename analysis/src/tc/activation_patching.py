"""Activation-patching helpers (experiment 027, step 6).

Pure math: commit layer = first layer whose target rank is in top-k; recovery of
a patch (how much of the clean-vs-counterfactual gap the patch restores); token
rank.  The torch driver is ``scripts/run_activation_patching.py``.

Protocol: ``../experiment-027-addendum6-2026-12-01-commit-layer-patching.md``.
"""

from __future__ import annotations

import numpy as np


def rank_of(logits_or_probs, token_id: int) -> int:
    x = np.asarray(logits_or_probs, dtype=np.float64)
    return int(np.sum(x > x[token_id])) + 1


def commit_layer(ranks, threshold: int = 3):
    """First layer index whose rank is in top-``threshold`` (else ``None``)."""
    for i, r in enumerate(ranks):
        if r <= threshold:
            return i
    return None


def recovery(base: float, cf: float, patched: float) -> float:
    """Fraction of the ``base -> cf`` gap restored by ``patched`` (nan if ~0)."""
    denom = base - cf
    if abs(denom) < 1e-12:
        return float("nan")
    return float((patched - cf) / denom)
