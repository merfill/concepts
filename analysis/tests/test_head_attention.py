"""Offline tests for head-level attention helpers (experiment 027)."""

import numpy as np

from tc.head_attention import (
    attention_to_positions,
    find_spans,
    head_curve,
    interframe_agreement,
    permutation_difference,
    positions_from_offsets,
    profile_distance,
    split_half_reliability,
    top_heads,
    topk_overlap,
)


def test_find_spans_word_boundaries():
    spans = find_spans("The opposite of hot is", ["hot", "opposite"])
    assert spans == [(4, 12), (16, 19)] or spans == [(16, 19), (4, 12)]
    assert len(spans) == 2


def test_positions_from_offsets():
    offsets = [(0, 0), (0, 3), (4, 6), (7, 10)]
    spans = [(4, 6)]
    assert positions_from_offsets(offsets, spans) == [2]
    spans = [(4, 10)]
    assert positions_from_offsets(offsets, spans) == [2, 3]
    assert positions_from_offsets([(0, 0)], [(0, 1)]) == []


def test_attention_to_positions():
    last = np.asarray([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    out = attention_to_positions(last, [1, 3])
    assert np.allclose(out, [0.3, 0.2])
    assert np.isnan(attention_to_positions(last, [])).all()


def test_split_half_reliability_high_for_consistent_profiles():
    rng = np.random.default_rng(0)
    base = rng.normal(size=20)
    X = base + rng.normal(size=(30, 20)) * 0.05
    assert split_half_reliability(X, n_splits=100, seed=0) > 0.9


def test_split_half_reliability_low_for_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 20))
    rho = split_half_reliability(X, n_splits=100, seed=0)
    assert -0.3 < rho < 0.3


def test_profile_distance_identical():
    a = np.asarray([1.0, 2.0, 3.0])
    d = profile_distance(a, a)
    assert np.isclose(d["euclid"], 0.0)
    assert np.isclose(d["spearman"], 1.0)


def test_permutation_difference_separated():
    a = np.zeros((10, 3))
    b = np.full((10, 3), 5.0)
    out = permutation_difference(a, b, n_perm=200, seed=0)
    assert out["observed"] > 0
    assert out["p"] < 0.02


def test_top_heads():
    profile = np.asarray([0.1, 0.5, 0.2, 0.4])
    top = top_heads(profile, n_heads=2, topk=2)
    assert top[0] == {"layer": 0, "head": 1, "value": 0.5}
    assert top[1]["layer"] == 1 and top[1]["head"] == 1


def test_topk_overlap_identical_and_disjoint():
    a = np.asarray([0.9, 0.1, 0.8, 0.2])
    assert np.isclose(topk_overlap(a, a, k=2), 1.0)
    b = np.asarray([0.1, 0.9, 0.2, 0.8])
    assert np.isclose(topk_overlap(a, b, k=2), 0.0)
    c = np.asarray([0.9, 0.1, 0.2, 0.8])
    assert np.isclose(topk_overlap(a, c, k=2), 1.0 / 3.0)


def test_interframe_agreement_identical_frames():
    base = np.random.default_rng(0).normal(size=12)
    out = interframe_agreement({0: base, 1: base.copy(), 2: base.copy()})
    assert np.isclose(out["mean_spearman"], 1.0)
    assert np.isclose(out["mean_jaccard"], 1.0)
    assert out["min_spearman"] == 1.0


def test_interframe_agreement_independent_frames():
    rng = np.random.default_rng(0)
    out = interframe_agreement({0: rng.normal(size=40),
                                1: rng.normal(size=40),
                                2: rng.normal(size=40)})
    assert out["mean_spearman"] < 0.3


def test_head_curve_reads_flat_index():
    profiles = {
        0: np.asarray([0.0, 0.0, 0.5, 0.0]),
        1: np.asarray([0.0, 0.0, 0.7, 0.0]),
    }
    curve = head_curve(profiles, layer=1, head=0, n_heads=2)
    assert curve == {"0": 0.5, "1": 0.7}
