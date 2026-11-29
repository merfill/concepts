"""Offline tests for the SimLex-999 helpers (experiment 024)."""

import numpy as np

from tc.simlex import (
    best_layer_permutation,
    cosine_similarity,
    hellinger_distance,
    hellinger_similarity,
    hidden_similarities,
    layer_curve,
    load_simlex,
    output_block,
    select_layer_cv,
    verdict,
)


def test_load_simlex(tmp_path):
    path = tmp_path / "SimLex-999.txt"
    path.write_text(
        "word1\tword2\tPOS\tSimLex999\tconc(w1)\tconc(w2)\tconcQ\tAssoc(USF)\tSimAssoc333\tSD(SimLex)\n"
        "old\tnew\tA\t1.58\t2.72\t2.81\t2\t7.25\t1\t0.41\n"
        "coast\tshore\tN\t9.0\t4.0\t4.0\t1\t1.0\t1\t0.2\n",
        encoding="utf-8",
    )
    rows = load_simlex(path)
    assert len(rows) == 2
    assert rows[0] == {"word1": "old", "word2": "new", "pos": "A", "score": 1.58}
    assert rows[1]["word1"] == "coast" and rows[1]["score"] == 9.0


def test_cosine_similarity():
    a = np.asarray([1.0, 0.0, 0.0])
    assert np.isclose(cosine_similarity(a, a), 1.0)
    assert np.isclose(cosine_similarity(a, np.asarray([0.0, 1.0, 0.0])), 0.0)
    assert cosine_similarity(a, np.zeros(3)) == 0.0


def test_hellinger():
    p = np.asarray([0.5, 0.5, 0.0])
    q = np.asarray([0.5, 0.5, 0.0])
    disjoint = np.asarray([0.0, 0.0, 1.0])
    assert np.isclose(hellinger_distance(p, q), 0.0)
    assert np.isclose(hellinger_similarity(p, q), 1.0)
    assert np.isclose(hellinger_distance(p, disjoint), 1.0)
    assert np.isclose(hellinger_similarity(p, disjoint), 0.0)


def test_hidden_similarities_layers():
    h1 = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    h2 = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    sims = hidden_similarities(h1, h2)
    assert np.allclose(sims, [1.0, 0.0, 1.0])


def _synthetic_signal(n=300, n_states=6, seed=0, layer=3):
    rng = np.random.default_rng(seed)
    human = rng.normal(size=n)
    sim = rng.normal(size=(n, n_states)) * 0.1
    sim[:, layer] += human
    controls = [rng.normal(size=n)]
    return sim, human, controls, layer


def test_layer_curve_finds_signal():
    sim, human, controls, layer = _synthetic_signal()
    curve = layer_curve(sim, human, controls)
    best = max(curve, key=lambda c: c["partial"])
    assert best["layer"] == layer
    assert best["partial"] > 0.9


def test_best_layer_permutation():
    sim, human, controls, layer = _synthetic_signal()
    result = best_layer_permutation(sim, human, controls, n_perm=100, seed=0)
    assert result["best_layer"] == layer
    assert result["partial"] > 0.9
    assert result["p"] < 0.01


def test_select_layer_cv():
    sim, human, controls, layer = _synthetic_signal()
    result = select_layer_cv(sim, human, controls, n_folds=5, seed=0)
    assert result["heldout_mean"] > 0.8
    assert result["selected_layers"].count(layer) >= 4


def test_output_block():
    rng = np.random.default_rng(0)
    human = rng.normal(size=300)
    sim = human + rng.normal(size=300) * 0.1
    controls = [rng.normal(size=300)]
    block = output_block(sim, human, controls, n_perm=100, seed=0)
    assert block["partial"] > 0.9
    assert block["p"] < 0.01


def test_verdict():
    cv = {"heldout_mean": 0.2}
    best = {"p": 0.001}
    out = {"partial": -0.1, "p": 0.5}
    assert verdict(cv, best, out)["hidden_signal"]
    assert not verdict(cv, best, out)["output_signal"]
    assert verdict(cv, best, out)["label"] == "signal"


def test_two_sided_detects_negative():
    sim, human, controls, layer = _synthetic_signal()
    sim_neg = sim.copy()
    sim_neg[:, layer] *= -1.0
    best = best_layer_permutation(sim_neg, human, controls, n_perm=100, seed=0,
                                  two_sided=True)
    assert best["best_layer"] == layer
    assert best["partial"] < -0.9
    assert best["p"] < 0.01
    cv = select_layer_cv(sim_neg, human, controls, n_folds=5, seed=0, two_sided=True)
    assert cv["heldout_abs_mean"] > 0.8
    out = output_block(-human, human, controls, n_perm=100, seed=0, two_sided=True)
    assert out["partial"] < -0.9
    assert out["p"] < 0.01


def test_verdict_two_sided():
    cv = {"heldout_mean": -0.2, "heldout_abs_mean": 0.2}
    best = {"p": 0.001}
    out = {"partial": 0.0, "abs_partial": 0.0, "p": 0.5}
    result = verdict(cv, best, out, two_sided=True)
    assert result["hidden_signal"]
    assert not result["output_signal"]
    assert result["two_sided"]
