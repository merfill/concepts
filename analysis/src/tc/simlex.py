"""SimLex-999 human similarity vs model distances (experiment 024, stage 2).

For each pair we feed both words separately into one fixed frame, read the last
hidden state at every layer and the full next-token distribution, and ask how
well the model similarity agrees with the human SimLex-999 rating.

Convention (as in 019/020/022): frame 0, last position, one forward per word.
Frequency and length are partialled out before the correlation.

Protocol: ``../experiment-024-2026-11-29-simlex.md``.
"""

from __future__ import annotations

import csv

import numpy as np
from scipy import stats

from .controls import residualize, spearman


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_simlex(path) -> list[dict]:
    """Read the official SimLex-999 tab-separated file (word1, word2, POS, score, ...)."""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for parts in reader:
            if not parts or parts[0].strip() == "word1":
                continue
            if len(parts) < 4:
                continue
            rows.append({
                "word1": parts[0].strip(),
                "word2": parts[1].strip(),
                "pos": parts[2].strip(),
                "score": float(parts[3]),
            })
    return rows


# ---------------------------------------------------------------------------
# Pairwise similarity
# ---------------------------------------------------------------------------

def cosine_similarity(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(a @ b / (na * nb))


def hellinger_distance(p, q) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    bc = float(np.sum(np.sqrt(np.clip(p, 0.0, None) * np.clip(q, 0.0, None))))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def hellinger_similarity(p, q) -> float:
    """1 - Hellinger distance; higher means more similar distributions."""
    return 1.0 - hellinger_distance(p, q)


def hidden_similarities(h1, h2) -> np.ndarray:
    """Cosine similarity between two (n_states, d) hidden-state stacks, per layer."""
    h1 = np.asarray(h1, dtype=np.float64)
    h2 = np.asarray(h2, dtype=np.float64)
    return np.asarray([cosine_similarity(h1[l], h2[l]) for l in range(h1.shape[0])])


# ---------------------------------------------------------------------------
# Correlations and controls
# ---------------------------------------------------------------------------

def spearman_with_p(a, b):
    result = stats.spearmanr(a, b)
    return float(result.correlation), float(result.pvalue)


def _residual_columns(sim_layers, controls) -> np.ndarray:
    sim_layers = np.asarray(sim_layers, dtype=np.float64)
    return np.column_stack([
        residualize(sim_layers[:, l], controls) for l in range(sim_layers.shape[1])
    ])


def layer_curve(sim_layers, human, controls) -> list[dict]:
    """Per-layer raw and partial Spearman against the human score."""
    sim_layers = np.asarray(sim_layers, dtype=np.float64)
    human = np.asarray(human, dtype=np.float64)
    human_resid = residualize(human, controls) if controls else human - human.mean()
    resids = _residual_columns(sim_layers, controls) if controls else sim_layers - sim_layers.mean(0)
    curve = []
    for layer in range(sim_layers.shape[1]):
        raw, p_raw = spearman_with_p(sim_layers[:, layer], human)
        partial = spearman(resids[:, layer], human_resid)
        curve.append({"layer": layer, "raw": raw, "p_raw": p_raw, "partial": partial})
    return curve


def best_layer_permutation(sim_layers, human, controls, n_perm: int = 500,
                           seed: int = 0, two_sided: bool = False) -> dict:
    """Best-layer partial Spearman with a permutation null that accounts for selection.

    With ``two_sided=True`` layers are ranked by ``|partial|`` and the null is the
    maximum absolute partial, so a negative relation is detected too.
    """
    sim_layers = np.asarray(sim_layers, dtype=np.float64)
    human = np.asarray(human, dtype=np.float64)
    human_resid = residualize(human, controls)
    resids = _residual_columns(sim_layers, controls)
    per_layer = np.asarray([spearman(resids[:, l], human_resid)
                            for l in range(sim_layers.shape[1])])
    ranking = np.abs(per_layer) if two_sided else per_layer
    best = int(np.nanargmax(ranking))
    partial = float(per_layer[best])
    observed = float(ranking[best])

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        shuffled = residualize(rng.permutation(human), controls)
        values = np.asarray([spearman(resids[:, l], shuffled)
                             for l in range(sim_layers.shape[1])])
        null[k] = float(np.nanmax(np.abs(values) if two_sided else values))
    p = (float(np.sum(null >= observed)) + 1.0) / (n_perm + 1.0)
    return {"best_layer": best, "partial": partial, "abs_partial": abs(partial),
            "p": p, "two_sided": two_sided,
            "per_layer_partial": per_layer.tolist(), "null_mean": float(np.mean(null))}


def select_layer_cv(sim_layers, human, controls, n_folds: int = 5, seed: int = 0,
                    two_sided: bool = False) -> dict:
    """Layer chosen on a training fold, evaluated on a held-out fold.

    Avoids reporting the best layer picked on the same pairs it is scored on.
    ``two_sided=True`` selects by ``|partial|`` on the training fold.
    """
    from sklearn.model_selection import KFold

    sim_layers = np.asarray(sim_layers, dtype=np.float64)
    human = np.asarray(human, dtype=np.float64)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    test_scores, selected = [], []
    for train_idx, test_idx in kf.split(sim_layers):
        ctrl_train = [c[train_idx] for c in controls]
        ctrl_test = [c[test_idx] for c in controls]
        train_resid = _residual_columns(sim_layers[train_idx], ctrl_train)
        human_train = residualize(human[train_idx], ctrl_train)
        per_layer = np.asarray([spearman(train_resid[:, l], human_train)
                                for l in range(sim_layers.shape[1])])
        ranking = np.abs(per_layer) if two_sided else per_layer
        best = int(np.nanargmax(ranking))
        selected.append(best)
        test_resid = residualize(sim_layers[test_idx, best], ctrl_test)
        human_test = residualize(human[test_idx], ctrl_test)
        test_scores.append(spearman(test_resid, human_test))
    scores = np.asarray(test_scores, dtype=np.float64)
    return {
        "heldout_mean": float(np.nanmean(scores)),
        "heldout_sd": float(np.nanstd(scores)),
        "heldout_abs_mean": float(np.nanmean(np.abs(scores))),
        "folds": scores.tolist(),
        "selected_layers": selected,
        "two_sided": two_sided,
    }


def output_block(sim, human, controls, n_perm: int = 500, seed: int = 0,
                 two_sided: bool = False) -> dict:
    """Raw/partial Spearman for a single (non-layer) similarity with permutation p."""
    sim = np.asarray(sim, dtype=np.float64)
    human = np.asarray(human, dtype=np.float64)
    raw, p_raw = spearman_with_p(sim, human)
    human_resid = residualize(human, controls)
    sim_resid = residualize(sim, controls)
    partial = spearman(sim_resid, human_resid)

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        shuffled = residualize(rng.permutation(human), controls)
        value = spearman(sim_resid, shuffled)
        null[k] = abs(value) if two_sided else value
    observed = abs(partial) if two_sided else partial
    p = (float(np.sum(null >= observed)) + 1.0) / (n_perm + 1.0)
    return {"raw": raw, "p_raw": p_raw, "partial": partial,
            "abs_partial": abs(partial), "p": p, "two_sided": two_sided,
            "null_mean": float(np.mean(null))}


def verdict(hidden_cv: dict, hidden_best: dict, output: dict,
            alpha: float = 0.01, two_sided: bool = False) -> dict:
    """Pre-registered readout: similarity signal surviving the controls.

    One-sided (SimLex): expect a positive relation.  Two-sided (HyperLex): any
    relation, because entailment and symmetric similarity need not align.
    """
    if two_sided:
        hidden_signal = hidden_best["p"] < alpha and hidden_cv["heldout_abs_mean"] > 0.0
        output_signal = output["p"] < alpha and output["abs_partial"] > 0.0
    else:
        hidden_signal = hidden_cv["heldout_mean"] > 0.0 and hidden_best["p"] < alpha
        output_signal = output["partial"] > 0.0 and output["p"] < alpha
    return {
        "hidden_signal": bool(hidden_signal),
        "output_signal": bool(output_signal),
        "hidden_heldout": hidden_cv["heldout_mean"],
        "hidden_p": hidden_best["p"],
        "output_partial": output["partial"],
        "output_p": output["p"],
        "alpha": alpha,
        "two_sided": two_sided,
        "label": "signal" if (hidden_signal or output_signal) else "absent",
    }
