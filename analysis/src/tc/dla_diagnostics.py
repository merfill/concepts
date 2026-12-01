"""DLA-diagnostics helpers (experiment 027, step 5).

Pure math: shrink ratio of a norm-aware DLA, sign agreement between two
per-head effect vectors, and MLP direct logit attribution (MLP output dot
unembedding row).  The torch driver is ``scripts/run_dla_diagnostics.py``.

Protocol: ``../experiment-027-addendum5-2026-12-01-dla-diagnostics.md``.
"""

from __future__ import annotations

import numpy as np


def shrink_ratio(raw, norm_aware) -> float:
    """``norm_aware / raw`` (nan if raw ~ 0)."""
    raw = float(raw)
    if abs(raw) < 1e-12:
        return float("nan")
    return float(norm_aware) / raw


def sign_agreement(a, b) -> float:
    """Fraction of entries (skipping ~0) where ``sign(a)==sign(b)``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = (np.abs(a) > 0) & (np.abs(b) > 0)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.sign(a[mask]) == np.sign(b[mask])))


def mlp_dla(mlp_output, u_t) -> float:
    """Direct logit attribution of an MLP output vector to token ``t``."""
    return float(np.asarray(mlp_output, dtype=np.float64)
                 @ np.asarray(u_t, dtype=np.float64))
