"""Offline tests for the layerwise distribution helpers (experiment 026)."""

import numpy as np
import torch
from scipy.spatial.distance import jensenshannon

from tc.layerwise_readout import (
    cosine_distance,
    curve_mean,
    curve_spearman,
    entropy,
    equivalence_curve,
    hidden_distance_layers,
    js,
    js_sparse,
    layer_norm_stats,
    lens_distributions,
    lens_sequence,
    pair_distance_layers,
    relation_analysis,
    standardize_layer,
    token_stats,
    topk_indices,
    topk_overlap,
)


def _norm(p):
    return np.asarray(p, dtype=np.float64) / np.sum(p)


def test_js_matches_scipy():
    p = _norm([0.2, 0.5, 0.3, 0.0])
    q = _norm([0.1, 0.1, 0.4, 0.4])
    assert np.isclose(js(p, q), jensenshannon(p, q) ** 2, atol=1e-12)


def test_js_identical_and_disjoint():
    p = _norm([0.5, 0.5, 0.0])
    q = _norm([0.0, 0.0, 1.0])
    assert np.isclose(js(p, p), 0.0, atol=1e-12)
    assert np.isclose(js(p, q), np.log(2), atol=1e-12)


def test_js_normalizes_inputs():
    a = np.asarray([2.0, 2.0, 0.0])
    b = np.asarray([0.0, 0.0, 4.0])
    assert np.isclose(js(a, b), np.log(2), atol=1e-12)


def test_entropy():
    assert np.isclose(entropy([0.5, 0.5]), np.log(2))
    assert np.isclose(entropy([1.0, 0.0, 0.0]), 0.0)


def test_topk_indices_and_overlap():
    p = np.asarray([0.1, 0.4, 0.3, 0.2])
    idx = topk_indices(p, 2)
    assert set(idx.tolist()) == {1, 2}
    q = np.asarray([0.0, 0.5, 0.1, 0.4])
    assert np.isclose(topk_overlap(idx, topk_indices(q, 2)), 0.5)
    assert topk_overlap([], []) == 1.0


def test_js_sparse_identical_and_disjoint():
    idx = np.asarray([0, 2])
    val = np.asarray([0.6, 0.4])
    assert np.isclose(js_sparse(idx, val, idx, val), 0.0, atol=1e-12)
    other = np.asarray([1, 3])
    oval = np.asarray([0.5, 0.5])
    assert np.isclose(js_sparse(idx, val, other, oval), np.log(2), atol=1e-12)


def test_lens_distributions_identity_norm():
    hidden = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    weight = torch.as_tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    probs = lens_distributions(hidden, lambda x: x, weight)
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0].argmax() == 0
    assert probs[1, 0] > probs[1, 1]


def test_lens_sequence_keeps_true_final_logits():
    hidden = np.zeros((3, 3), dtype=np.float64)
    final = torch.as_tensor([0.0, 5.0, 1.0])
    weight = torch.eye(3)
    probs = lens_sequence(hidden, final, lambda x: 2.0 * x, weight)
    assert np.allclose(probs[0], np.full(3, 1.0 / 3.0))
    expected_last = torch.softmax(final, dim=-1).numpy()
    assert np.allclose(probs[-1], expected_last)


def test_token_stats():
    p = np.asarray([0.1, 0.05, 0.6, 0.25])
    s = token_stats(p, own_id=2, frame_id=0)
    assert np.isclose(s["p_own"], 0.6)
    assert s["rank_own"] == 0
    assert s["top1_own"]
    assert np.isclose(s["p_frame"], 0.1)
    s2 = token_stats(p, own_id=0, frame_id=1)
    assert s2["rank_own"] == 2
    assert not s2["top1_own"]
    assert np.isclose(s2["p_frame"], 0.05)


def test_cosine_distance():
    a = np.asarray([1.0, 0.0])
    assert np.isclose(cosine_distance(a, a), 0.0)
    assert np.isclose(cosine_distance(a, np.asarray([0.0, 1.0])), 1.0)
    assert cosine_distance(a, np.zeros(2)) == 1.0


def test_standardize_layer():
    X = np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    Z = standardize_layer(X)
    assert np.allclose(Z.mean(axis=0), 0.0)
    assert np.allclose(Z.std(axis=0), 1.0)


def test_layer_norm_stats_rank_one():
    base = np.asarray([1.0, 2.0, 3.0])
    H = np.stack([base * c for c in (1.0, 2.0, 3.0)], axis=0)[:, None, :]
    stats = layer_norm_stats(H)
    assert stats[0]["pc1_share"] > 0.999
    assert np.isclose(stats[0]["pr"], 1.0, atol=1e-6)
    assert stats[0]["norm_mean"] > 0.0


def test_curve_helpers():
    A = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    assert curve_mean(A) == [2.0, 3.0]
    assert np.isclose(curve_spearman([1, 2, 3], [1, 2, 3]), 1.0)


def test_pair_and_hidden_distance_layers():
    sparse_a = [(np.asarray([0]), np.asarray([1.0])),
                (np.asarray([0]), np.asarray([1.0]))]
    sparse_b = [(np.asarray([0]), np.asarray([1.0])),
                (np.asarray([1]), np.asarray([1.0]))]
    d = pair_distance_layers(sparse_a, sparse_b)
    assert np.isclose(d[0], 0.0)
    assert np.isclose(d[1], np.log(2), atol=1e-12)
    h = hidden_distance_layers(np.asarray([[1.0, 0.0], [1.0, 0.0]]),
                               np.asarray([[1.0, 0.0], [0.0, 1.0]]))
    assert np.isclose(h[0], 0.0) and np.isclose(h[1], 1.0)


def test_relation_analysis_finds_layer():
    rng = np.random.default_rng(0)
    n_pairs, n_layers, layer = 300, 6, 3
    human = rng.normal(size=n_pairs)
    dist = rng.normal(size=(n_pairs, n_layers)) * 0.1
    dist[:, layer] = -human
    controls = [rng.normal(size=n_pairs)]
    out = relation_analysis(dist, human, controls, n_perm=50, seed=0)
    assert out["best"]["best_layer"] == layer
    assert out["best"]["partial"] > 0.9


def test_equivalence_curve_perfect():
    D = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.5, 0.2]])
    assert np.allclose(equivalence_curve(D, D), 1.0)
