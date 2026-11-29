"""Human norms for WordNet relations (experiment 023, stage 1: model-free).

We check whether the WordNet proxy that built the 020 stimuli agrees with human
judgements.  The resource is HyperLex (Vulic et al., 2017): 2163 noun pairs,
each rated for graded lexical entailment ("to what degree is X a type of Y?").

The core comparison is *directional*: is WORD1 a (transitive) hyponym of WORD2
under the first noun synset, and at what distance.  HyperLex ``TYPE`` is itself
WordNet-derived, so it is not used as ground truth; the human ``AVG_SCORE`` is.
``TYPE`` is only a descriptive breakdown.

Protocol: ``../experiment-023-2026-11-29-human-norms.md``.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from .controls import spearman


# ---------------------------------------------------------------------------
# HyperLex
# ---------------------------------------------------------------------------

def load_hyperlex(path) -> list[dict]:
    """Read the official HyperLex noun file (whitespace-separated).

    Columns: ``WORD1 WORD2 POS TYPE AVG_SCORE AVG_SCORE_0_10 STD`` followed by
    the individual ratings.  We keep the first eight numeric/text fields.
    """
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts or parts[0] == "WORD1":
                continue
            if len(parts) < 7:
                continue
            word1, word2, pos, rel, score, score10, std = parts[:7]
            rows.append({
                "word1": word1.strip().lower(),
                "word2": word2.strip().lower(),
                "pos": pos.strip(),
                "type": rel.strip(),
                "score": float(score),
                "score_0_10": float(score10),
                "std": float(std),
                "ratings": [int(x) for x in parts[7:] if _as_int(x) is not None],
            })
    return rows


def _as_int(token) -> int | None:
    try:
        return int(token)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# WordNet graph helpers (pure; operate on any synset-like object)
# ---------------------------------------------------------------------------

def _parents(synset) -> list:
    """Direct hypernyms, including instance hypernyms when available."""
    out = list(synset.hypernyms())
    inst = getattr(synset, "instance_hypernyms", None)
    if inst is not None:
        out.extend(inst())
    return out


def hypernym_distance(x, y, max_depth: int = 20) -> int | None:
    """Shortest distance from ``x`` up to ``y`` along hypernym edges.

    Returns 0 when both are the same synset, ``None`` when ``y`` is not a
    transitive hypernym of ``x``.  BFS so the first hit is the shortest.
    """
    if x is None or y is None:
        return None
    if x.name() == y.name():
        return 0
    seen = {x.name()}
    queue = deque([(x, 0)])
    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for parent in _parents(node):
            name = parent.name()
            if name == y.name():
                return depth + 1
            if name in seen:
                continue
            seen.add(name)
            queue.append((parent, depth + 1))
    return None


def shares_hypernym(x, y) -> bool:
    """True when ``x`` and ``y`` share at least one direct hypernym (siblings)."""
    if x is None or y is None:
        return False
    px = {p.name() for p in _parents(x)}
    py = {p.name() for p in _parents(y)}
    return bool(px & py)


def hypernym_class(x, y, max_depth: int = 20) -> str:
    """Our WordNet class for the ordered pair (WORD1 -> WORD2)."""
    distance = hypernym_distance(x, y, max_depth)
    if distance is not None:
        if distance == 0:
            return "syn"
        return f"hyp-{distance}"
    if x is not None and y is not None and x.name() == y.name():
        return "syn"
    if shares_hypernym(x, y):
        return "cohyp"
    return "no-rel"


def entailment_score(x, y, max_depth: int = 20) -> float:
    """Continuous is-a score: 1 at distance 0, decaying with distance, 0 if absent."""
    distance = hypernym_distance(x, y, max_depth)
    if distance is None:
        return 0.0
    return 1.0 / (1.0 + distance)


def wup_score(x, y) -> float:
    """Wu-Palmer similarity, 0 when undefined or not available."""
    if x is None or y is None:
        return 0.0
    value = x.wup_similarity(y)
    return float(value) if value is not None else 0.0


def annotate_with_wordnet(rows, first_synset=None, max_depth: int = 20) -> list[dict]:
    """Attach WordNet features to each HyperLex row.

    ``first_synset`` maps a word to its fixed first noun synset (defaults to the
    020/012 convention).  Rows whose two words are not resolved are kept with
    ``wn_class == "unresolved"`` so they can be counted but excluded from tests.
    """
    if first_synset is None:
        from .slot_relations import anchor_synset

        def first_synset(word):
            return anchor_synset(word, "noun")

    out: list[dict] = []
    for row in rows:
        x = first_synset(row["word1"])
        y = first_synset(row["word2"])
        rec = dict(row)
        rec["wn_x"] = x.name() if x is not None else None
        rec["wn_y"] = y.name() if y is not None else None
        if x is not None and y is not None:
            rec["dist"] = hypernym_distance(x, y, max_depth)
            rec["wn_class"] = hypernym_class(x, y, max_depth)
            rec["score_inv_dist"] = entailment_score(x, y, max_depth)
            rec["score_wup"] = wup_score(x, y)
        else:
            rec["dist"] = None
            rec["wn_class"] = "unresolved"
            rec["score_inv_dist"] = 0.0
            rec["score_wup"] = 0.0
        out.append(rec)
    return out


def add_zipf(rows) -> list[dict]:
    """Attach per-word Zipf frequencies and their minimum."""
    from wordfreq import zipf_frequency

    out: list[dict] = []
    for row in rows:
        rec = dict(row)
        rec["zipf1"] = float(zipf_frequency(rec["word1"], "en"))
        rec["zipf2"] = float(zipf_frequency(rec["word2"], "en"))
        rec["min_zipf"] = min(rec["zipf1"], rec["zipf2"])
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def resolved(rows) -> list[dict]:
    return [r for r in rows if r.get("wn_class") != "unresolved"]


def is_a(r, max_dist: int = 4) -> bool:
    """Binary WordNet proxy: a hypernym path no deeper than ``max_dist``."""
    dist = r.get("dist")
    return dist is not None and dist > 0 and dist <= max_dist


def _binary_human(r, threshold: float) -> int:
    return 1 if r["score"] >= threshold else 0


def auc_is_a(rows, threshold: float = 3.0, max_dist: int = 4) -> float:
    """AUC of our binary is-a against the human 'high entailment' label."""
    rows = resolved(rows)
    truth = np.asarray([_binary_human(r, threshold) for r in rows], dtype=int)
    if truth.size == 0 or truth.min() == truth.max():
        return float("nan")
    scores = np.asarray([1.0 if is_a(r, max_dist) else 0.0 for r in rows])
    return float(roc_auc_score(truth, scores))


def auc_continuous(rows, key: str = "score_inv_dist", threshold: float = 3.0) -> float:
    """AUC of a continuous WordNet score against the human label."""
    rows = resolved(rows)
    truth = np.asarray([_binary_human(r, threshold) for r in rows], dtype=int)
    if truth.size == 0 or truth.min() == truth.max():
        return float("nan")
    scores = np.asarray([r[key] for r in rows], dtype=float)
    return float(roc_auc_score(truth, scores))


def spearman_with_p(rows, key: str = "score_inv_dist"):
    rows = resolved(rows)
    if len(rows) < 3:
        return float("nan"), float("nan")
    x = np.asarray([r[key] for r in rows], dtype=float)
    y = np.asarray([r["score"] for r in rows], dtype=float)
    result = stats.spearmanr(x, y)
    return float(result.correlation), float(result.pvalue)


def confusion(rows, threshold: float = 3.0, max_dist: int = 4) -> dict:
    """Confusion of our binary is-a vs human high entailment (resolved rows)."""
    tp = fp = fn = tn = 0
    for r in resolved(rows):
        pred = is_a(r, max_dist)
        truth = _binary_human(r, threshold) == 1
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and truth:
            fn += 1
        else:
            tn += 1

    def safe(num, den):
        return float(num) / den if den else float("nan")

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": safe(tp, tp + fp),
        "recall": safe(tp, tp + fn),
        "false_positive_rate": safe(fp, fp + tn),
        "false_negative_rate": safe(fn, fn + tp),
    }


def proxy_noise(rows, max_dist: int = 4, human_low: float = 2.0,
                human_high: float = 4.0) -> dict:
    """How noisy the WordNet proxy is in both directions (resolved rows).

    ``false_is_a``: WordNet says is-a but humans rate it low.
    ``missed_is_a``: WordNet says no is-a but humans rate it high.
    """
    rows = resolved(rows)
    hyp = [r for r in rows if is_a(r, max_dist)]
    non = [r for r in rows if not is_a(r, max_dist)]

    def frac(subset, pred):
        return float(np.mean([1.0 if pred(r) else 0.0 for r in subset])) if subset else float("nan")

    return {
        "n_is_a": len(hyp),
        "n_non_is_a": len(non),
        "false_is_a": frac(hyp, lambda r: r["score"] < human_low),
        "false_is_a_below_3": frac(hyp, lambda r: r["score"] < 3.0),
        "missed_is_a": frac(non, lambda r: r["score"] >= human_high),
        "mean_human_is_a": float(np.mean([r["score"] for r in hyp])) if hyp else float("nan"),
        "mean_human_non_is_a": float(np.mean([r["score"] for r in non])) if non else float("nan"),
    }


def group_breakdown(rows, key: str) -> dict:
    """Mean human score and count per value of ``key``, sorted by value."""
    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(str(r.get(key)), []).append(r["score"])
    return {
        name: {"n": len(values), "mean_score": float(np.mean(values))}
        for name, values in sorted(groups.items())
    }


def bootstrap_spearman(rows, key: str = "score_inv_dist", n_boot: int = 1000,
                       seed: int = 0) -> dict:
    """Bootstrap CI for the Spearman of a WordNet score and the human score."""
    rows = resolved(rows)
    if len(rows) < 3:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    x = np.asarray([r[key] for r in rows], dtype=float)
    y = np.asarray([r["score"] for r in rows], dtype=float)
    n = x.size
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rho = spearman(x[idx], y[idx])
        if np.isfinite(rho):
            values.append(rho)
    if not values:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    values = np.asarray(values)
    return {
        "mean": float(values.mean()),
        "lo": float(np.percentile(values, 2.5)),
        "hi": float(np.percentile(values, 97.5)),
    }


def summarize(rows, threshold: float = 3.0, max_dist: int = 4,
              n_boot: int = 1000, seed: int = 0) -> dict:
    """Full metric block for one slice (e.g. all pairs or the Zipf subset)."""
    rows = resolved(rows)
    rho_dist, p_dist = spearman_with_p(rows, "score_inv_dist")
    rho_wup, p_wup = spearman_with_p(rows, "score_wup")
    return {
        "n": len(rows),
        "human_threshold": threshold,
        "max_dist": max_dist,
        "auc_is_a": auc_is_a(rows, threshold, max_dist),
        "auc_inv_dist": auc_continuous(rows, "score_inv_dist", threshold),
        "auc_wup": auc_continuous(rows, "score_wup", threshold),
        "spearman_inv_dist": {"rho": rho_dist, "p": p_dist,
                              "bootstrap": bootstrap_spearman(rows, "score_inv_dist", n_boot, seed)},
        "spearman_wup": {"rho": rho_wup, "p": p_wup,
                         "bootstrap": bootstrap_spearman(rows, "score_wup", n_boot, seed)},
        "confusion": confusion(rows, threshold, max_dist),
        "noise": proxy_noise(rows, max_dist),
    }


def verdict(full: dict, zipf: dict, min_rho: float = 0.6, min_auc: float = 0.8,
            max_noise: float = 0.15) -> dict:
    """Pre-registered success/fail for the WordNet proxy (on the Zipf subset)."""
    noise = zipf["noise"]["false_is_a_below_3"]
    rho = zipf["spearman_inv_dist"]["rho"]
    auc = zipf["auc_is_a"]
    passed = (
        np.isfinite(auc) and auc >= min_auc
        and np.isfinite(noise) and noise <= max_noise
    )
    return {
        "passed": bool(passed),
        "auc_ok": bool(np.isfinite(auc) and auc >= min_auc),
        "noise_ok": bool(np.isfinite(noise) and noise <= max_noise),
        "spearman_ok": bool(np.isfinite(rho) and rho >= min_rho),
        "label": "proxy_ok" if passed else "proxy_weak",
        "thresholds": {"min_auc": min_auc, "max_noise": max_noise, "min_rho": min_rho},
    }
