"""Offline tests for the human-norms helpers (experiment 023, stage 1)."""

import numpy as np

from tc.human_norms import (
    add_zipf,
    annotate_with_wordnet,
    auc_is_a,
    bootstrap_spearman,
    confusion,
    entailment_score,
    group_breakdown,
    hypernym_class,
    hypernym_distance,
    is_a,
    load_hyperlex,
    proxy_noise,
    resolved,
    shares_hypernym,
    spearman_with_p,
)


class FakeSynset:
    def __init__(self, name, parents=(), wup=0.5):
        self._name = name
        self._parents = list(parents)
        self._wup = wup

    def name(self):
        return self._name

    def hypernyms(self):
        return list(self._parents)

    def instance_hypernyms(self):
        return []

    def wup_similarity(self, other):
        return self._wup


def test_load_hyperlex(tmp_path):
    path = tmp_path / "hyperlex.txt"
    path.write_text(
        "WORD1 WORD2 POS TYPE AVG_SCORE AVG_SCORE_0_10 STD SCORES..\n"
        "dog animal N hyp-2 5.50 9.17 0.70 6 5 6 5\n"
        "radish carrot N cohyp 0.09 0.15 0.29 0 0 1\n",
        encoding="utf-8",
    )
    rows = load_hyperlex(path)
    assert len(rows) == 2
    assert rows[0]["word1"] == "dog"
    assert rows[0]["type"] == "hyp-2"
    assert rows[0]["score"] == 5.5
    assert rows[0]["ratings"] == [6, 5, 6, 5]
    assert rows[1]["ratings"] == [0, 0, 1]


def test_hypernym_distance_chain():
    root = FakeSynset("entity")
    mid = FakeSynset("animal", [root])
    leaf = FakeSynset("dog", [mid])
    assert hypernym_distance(leaf, root) == 2
    assert hypernym_distance(leaf, mid) == 1
    assert hypernym_distance(leaf, leaf) == 0
    assert hypernym_distance(root, leaf) is None


def test_shares_hypernym_and_class():
    root = FakeSynset("animal")
    dog = FakeSynset("dog", [root])
    cat = FakeSynset("cat", [root])
    car = FakeSynset("car")
    assert shares_hypernym(dog, cat)
    assert not shares_hypernym(dog, car)
    assert hypernym_class(dog, root) == "hyp-1"
    assert hypernym_class(dog, cat) == "cohyp"
    assert hypernym_class(dog, car) == "no-rel"
    assert hypernym_class(dog, dog) == "syn"


def test_entailment_score_monotonic():
    root = FakeSynset("entity")
    mid = FakeSynset("animal", [root])
    leaf = FakeSynset("dog", [mid])
    assert entailment_score(leaf, leaf) == 1.0
    assert entailment_score(leaf, mid) > entailment_score(leaf, root) > 0.0
    assert entailment_score(root, leaf) == 0.0


def test_annotate_with_wordnet():
    root = FakeSynset("animal")
    dog = FakeSynset("dog", [root])
    lookup = {"dog": dog, "animal": root, "mystery": None}
    rows = [
        {"word1": "dog", "word2": "animal", "pos": "N", "type": "hyp-1", "score": 5.0},
        {"word1": "mystery", "word2": "animal", "pos": "N", "type": "no-rel", "score": 0.0},
    ]
    out = annotate_with_wordnet(rows, first_synset=lambda w: lookup.get(w))
    assert out[0]["wn_class"] == "hyp-1"
    assert out[0]["dist"] == 1
    assert out[1]["wn_class"] == "unresolved"
    assert len(resolved(out)) == 1


def _metric_row(dist, score):
    return {
        "dist": dist,
        "score": score,
        "wn_class": "unresolved" if dist is None else "hyp-x",
        "score_inv_dist": 0.0 if dist is None else 1.0 / (1.0 + dist),
        "score_wup": 0.0 if dist is None else 1.0 / (1.0 + dist),
    }


def test_is_a_and_auc():
    rows = [
        _metric_row(1, 5.0), _metric_row(2, 4.5), _metric_row(3, 5.5),
        _metric_row(None, 0.0), _metric_row(None, 1.0), _metric_row(5, 0.5),
    ]
    assert is_a(rows[0]) and is_a(rows[1]) and is_a(rows[2])
    assert not is_a(rows[3]) and not is_a(rows[5])
    assert auc_is_a(rows, threshold=3.0, max_dist=4) == 1.0


def test_confusion_and_noise():
    rows = [
        _metric_row(1, 5.0),   # TP
        _metric_row(1, 1.0),   # FP (WordNet is-a, human low)
        _metric_row(5, 5.0),   # FN (resolved but beyond max_dist)
        _metric_row(5, 0.0),   # TN
    ]
    c = confusion(rows, threshold=3.0, max_dist=4)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    n = proxy_noise(rows, max_dist=4)
    assert n["n_is_a"] == 2 and n["n_non_is_a"] == 2
    assert np.isclose(n["false_is_a"], 0.5)
    assert np.isclose(n["false_is_a_below_3"], 0.5)
    assert np.isclose(n["missed_is_a"], 0.5)


def test_spearman_and_bootstrap():
    rows = [_metric_row(d, 6.0 - d) for d in range(1, 6)] * 4
    rho, p = spearman_with_p(rows, "score_inv_dist")
    assert rho > 0.9
    ci = bootstrap_spearman(rows, "score_inv_dist", n_boot=200, seed=0)
    assert ci["lo"] <= ci["mean"] <= ci["hi"]


def test_group_breakdown():
    rows = [
        {"type": "hyp-1", "score": 5.0},
        {"type": "hyp-1", "score": 4.0},
        {"type": "no-rel", "score": 0.0},
    ]
    table = group_breakdown(rows, "type")
    assert table["hyp-1"]["n"] == 2
    assert np.isclose(table["hyp-1"]["mean_score"], 4.5)
    assert np.isclose(table["no-rel"]["mean_score"], 0.0)
