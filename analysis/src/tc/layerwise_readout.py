"""Layerwise distribution dynamics (experiment 026).

Logit-lens distributions ``p_l = softmax(W_U N(h_l))`` for every layer, plus the
metrics that describe how they evolve toward the real output ``p_L``:
convergence, step changes, entropy/support, relation signal, hidden/output
equivalence, and a norm/anisotropy audit.

Pure helpers are model-free and tested offline; the model loop lives in
``scripts/run_layerwise_dynamics.py``.

Protocol: ``../experiment-026-2026-11-30-layerwise-distribution-dynamics.md``.
"""

from __future__ import annotations

import numpy as np
import torch

from .simlex import layer_curve, best_layer_permutation, output_block


def js(p, q) -> float:
    """Jensen-Shannon divergence in nats (equals scipy ``jensenshannon(...)**2``)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("js expects equal-length vectors")
    sp, sq = p.sum(), q.sum()
    if sp <= 0 or sq <= 0:
        return float("nan")
    p = p / sp
    q = q / sq
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * (kl(p, m) + kl(q, m))


def entropy(p) -> float:
    """Shannon entropy in nats."""
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def topk_indices(p, k: int) -> np.ndarray:
    """Indices of the ``k`` largest entries (unordered)."""
    p = np.asarray(p, dtype=np.float64)
    k = min(int(k), p.size)
    return np.argpartition(-p, k - 1)[:k]


def topk_overlap(idx_a, idx_b) -> float:
    """Jaccard-like share of shared top-k indices relative to the larger set."""
    a = {int(x) for x in idx_a}
    b = {int(x) for x in idx_b}
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a), len(b))


def js_sparse(idx_p, val_p, idx_q, val_q) -> float:
    """JS on the union of two stored top-k supports, renormalized (shared-topk rule)."""
    idx = np.union1d(np.asarray(idx_p), np.asarray(idx_q))
    pp = np.zeros(idx.size, dtype=np.float64)
    qq = np.zeros(idx.size, dtype=np.float64)
    pp[np.searchsorted(idx, idx_p)] = np.asarray(val_p, dtype=np.float64)
    qq[np.searchsorted(idx, idx_q)] = np.asarray(val_q, dtype=np.float64)
    return js(pp, qq)


def find_final_norm(model):
    """Locate the final normalization module (GPT-2, Qwen, GPT-NeoX)."""
    for path in ("model.norm", "transformer.ln_f", "gpt_neox.final_layer_norm"):
        obj, ok = model, True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok:
            return obj
    raise AttributeError("final norm not found")


def lens_distributions(hidden, norm, weight, bias=None) -> np.ndarray:
    """Logit-lens distributions for a stack of residual states.

    ``hidden`` is ``(n_states, d)``; returns ``(n_states, V)`` float64.  This is
    the plain "apply final norm then head" probe; for a model forward use
    :func:`lens_sequence`, which keeps the true final logits for the last state.
    """
    x = torch.as_tensor(np.asarray(hidden), dtype=torch.float32)
    with torch.no_grad():
        z = norm(x)
        logits = z @ weight.T
        if bias is not None:
            logits = logits + bias
        probs = torch.softmax(logits.float(), dim=-1)
    return probs.double().cpu().numpy()


def lens_sequence(hidden, final_logits, norm, weight, bias=None) -> np.ndarray:
    """Lensed distributions per layer with the true final output at ``-1``.

    Recent ``transformers`` versions return the last ``hidden_state`` *after*
    the final norm, so applying the norm again would distort ``p_L``.  We lens
    every earlier state with the final norm and use the model's real logits for
    the final position, so ``p_L`` is always the true next-token distribution.
    """
    x = torch.as_tensor(np.asarray(hidden), dtype=torch.float32)
    final = torch.as_tensor(final_logits, dtype=torch.float32)
    probs = []
    with torch.no_grad():
        for l in range(x.shape[0]):
            if l == x.shape[0] - 1:
                logits = final
            else:
                logits = norm(x[l]) @ weight.T
                if bias is not None:
                    logits = logits + bias
            probs.append(torch.softmax(logits.float(), dim=-1))
    return torch.stack(probs).double().cpu().numpy()


def token_stats(p, own_id: int, frame_id: int | None = None) -> dict:
    """Mass, rank and top-1 hit of a concept token (and a frame token)."""
    p = np.asarray(p, dtype=np.float64)
    own = float(p[own_id]) if 0 <= own_id < p.size else 0.0
    out = {
        "p_own": own,
        "rank_own": int((p > own).sum()),
        "top1_own": bool(int(np.argmax(p)) == own_id),
    }
    if frame_id is not None:
        out["p_frame"] = float(p[frame_id]) if 0 <= frame_id < p.size else 0.0
    return out


def cosine_distance(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 1.0
    return float(1.0 - a @ b / (na * nb))


def standardize_layer(X) -> np.ndarray:
    """Per-feature z-score of an ``(n_items, d)`` cloud."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (X - mu) / sd


def layer_norm_stats(H) -> list[dict]:
    """Per-layer norm and anisotropy of an ``(n_items, n_layers, d)`` cloud."""
    H = np.asarray(H, dtype=np.float64)
    n_items, n_layers, _ = H.shape
    out = []
    for l in range(n_layers):
        X = H[:, l, :]
        norms = np.linalg.norm(X, axis=1)
        Xc = X - X.mean(axis=0, keepdims=True)
        _, s, _ = np.linalg.svd(Xc, full_matrices=False)
        lam = s ** 2
        total = float(lam.sum())
        pr = float((lam.sum() ** 2) / (lam ** 2).sum()) if total > 0 else 0.0
        pc1 = float(lam[0] / total) if total > 0 else 0.0
        out.append({
            "layer": l,
            "norm_mean": float(norms.mean()),
            "norm_sd": float(norms.std()),
            "pr": pr,
            "pc1_share": pc1,
        })
    return out


def curve_mean(values) -> list[float]:
    """Per-layer mean of an ``(n_items, n_layers)`` array of per-item curves."""
    A = np.asarray(values, dtype=np.float64)
    return [float(x) for x in np.nanmean(A, axis=0)]


def curve_spearman(a, b) -> float:
    """Spearman between two per-layer curves."""
    from .controls import spearman

    return spearman(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))


def pair_distance_layers(sparse_a, sparse_b) -> list[float]:
    """Per-layer JS between two words' stored lensed top-k supports."""
    return [js_sparse(sparse_a[l][0], sparse_a[l][1], sparse_b[l][0], sparse_b[l][1])
            for l in range(len(sparse_a))]


def hidden_distance_layers(h_a, h_b, metric: str = "cosine") -> list[float]:
    """Per-layer hidden-state distance between two ``(n_layers, d)`` stacks."""
    h_a = np.asarray(h_a, dtype=np.float64)
    h_b = np.asarray(h_b, dtype=np.float64)
    out = []
    for l in range(h_a.shape[0]):
        if metric == "cosine":
            out.append(cosine_distance(h_a[l], h_b[l]))
        elif metric == "euclid":
            out.append(float(np.linalg.norm(h_a[l] - h_b[l])))
        else:
            raise ValueError(f"unknown metric: {metric}")
    return out


def relation_analysis(dist_layers, human, controls, n_perm: int = 200,
                      seed: int = 0, two_sided: bool = False) -> dict:
    """Per-layer relation signal from pairwise distances (closer = more related)."""
    sim_layers = -np.asarray(dist_layers, dtype=np.float64)
    curve = layer_curve(sim_layers, human, controls)
    best = best_layer_permutation(sim_layers, human, controls, n_perm, seed, two_sided)
    out = output_block(sim_layers[:, -1], human, controls, n_perm, seed, two_sided)
    return {"curve": curve, "best": best, "last_layer": out}


def equivalence_curve(dist_hidden, dist_output) -> list[float]:
    """Per-layer Spearman between hidden-RDM and output-RDM (both distances)."""
    from .controls import spearman

    dist_hidden = np.asarray(dist_hidden, dtype=np.float64)
    dist_output = np.asarray(dist_output, dtype=np.float64)
    return [spearman(dist_hidden[:, l], dist_output[:, l])
            for l in range(dist_hidden.shape[1])]
