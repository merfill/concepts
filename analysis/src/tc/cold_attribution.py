"""Cold-attribution helpers (experiment 027, step 7).

Pure math: probability of a target token from logits, and the layer/head with
the largest absolute effect.  The torch driver is
``scripts/run_cold_attribution.py``.

Protocol: ``../experiment-027-addendum7-2026-12-01-cold-lift-attribution.md``.
"""

from __future__ import annotations

import numpy as np


def p_of(logits, token_id: int) -> float:
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return float(e[token_id] / e.sum())


def softmax_full(logits) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def specificity(delta_p: float, js: float) -> float:
    """Cold-specific effect per unit of global distribution shift (nan if js~0)."""
    if js < 1e-12:
        return float("nan")
    return float(delta_p) / float(js)


def argmax_abs(values) -> int:
    return int(np.argmax(np.abs(np.asarray(values, dtype=np.float64))))
