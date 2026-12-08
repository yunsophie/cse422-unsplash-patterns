"""Tests for clustering (src/analysis/cluster.py) and the visual test (src/analysis/visual.py)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from conftest import planted_matrix
from src.analysis.cluster import (
    choose_k,
    cluster_features,
    collection_shares,
    keyword_coherence,
    kmeans_labels,
    relabel_by_size,
    split_half_ari,
    stability_summary,
    title_words,
    top_title_words,
)
from src.analysis.visual import (
    NOT_VISUAL_UPPER,
    VISUAL_LOWER,
    bootstrap_interval,
    visual_label,
    visual_test,
)
from src.decompose import get_fit

# --- Clustering ---------------------------------------------------------------------


@pytest.mark.parametrize("method", ["svd", "svd-reg"])
def test_kmeans_recovers_planted_groups(method):
    # Not pca: it skips component 1 because on the real data that component is
    # popularity (corr 0.94 with photo count). The planted matrix has no
    # popularity skew, so there pca's component 1 is one of the 3 group
    # directions, and skipping it merges groups.
    A, groups = planted_matrix()  # 4 groups of 20 photos
    d = get_fit(method)(A, 6, 0)
    labels = kmeans_labels(cluster_features(d, 3), 4, seed=0, n_init=20)
    assert adjusted_rand_score(groups, labels) > 0.95


def test_split_half_stability_high_on_planted_groups():
    A, _ = planted_matrix(photos_per=30, colls_per=20)
    per_split = split_half_ari(A, get_fit("svd"), [4], n_splits=2, seed=0, n_init=10)
    assert stability_summary(per_split)["mean_ari"].iloc[0] > 0.8


def test_choose_k_prefers_smaller_within_tolerance():
    table = pd.DataFrame({"K": [6, 8, 10, 12], "mean_ari": [0.40, 0.50, 0.49, 0.45]})
    assert choose_k(table, 0.02) == 8  # 10 is within 0.02 of 8, but 8 is smaller
    table = pd.DataFrame({"K": [6, 8, 10], "mean_ari": [0.40, 0.47, 0.50]})
    assert choose_k(table, 0.02) == 10  # 8 is 0.03 below the best
    table = pd.DataFrame({"K": [6, 8, 10], "mean_ari": [0.49, 0.47, 0.50]})
    assert choose_k(table, 0.02) == 6


def test_relabel_by_size():
    np.testing.assert_array_equal(relabel_by_size(np.array([2, 2, 0, 1, 1, 1])),
                                  [1, 1, 2, 0, 0, 0])


def test_title_words():
    assert title_words("Dogs | Canine Creatures") == ["dog", "canine", "creature"]
    assert title_words("Glass & Grass of the City 2019") == ["glass", "grass", "city"]
    assert title_words("Cats & cats, my CATS") == ["cat"]
    assert title_words("a b of") == []


def test_top_words_and_collection_shares():
    # photos 0-1 in cluster 0, photos 2-3 in cluster 1
    A = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=float))
    labels = np.array([0, 0, 1, 1])
    shares = collection_shares(A, labels, 2)
    np.testing.assert_allclose(shares, [[1, 0], [0.5, 0.5], [0, 1]])
    words = top_title_words(["Red dogs", "dog photos", "blue cats"], shares.argmax(axis=1), 2, 3)
    assert dict(words[0]) == {"dog": 2, "red": 1, "photo": 1}
    assert dict(words[1]) == {"blue": 1, "cat": 1}


def test_keyword_coherence_detects_shared_keywords():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(200)]
    sets, labels = [], []
    for c in range(2):
        for _ in range(100):
            if c == 0:  # cluster 0 shares a small vocabulary
                words = rng.choice(vocab[:15], 8, replace=False)
            else:
                words = rng.choice(vocab, 8, replace=False)
            sets.append(frozenset(words))
            labels.append(c)
    table = keyword_coherence(sets, np.array(labels), 2, n_pairs=500, n_baseline=3, seed=0)
    assert table.loc[0, "coherence_ratio"] > 2
    assert table.loc[1, "coherence_ratio"] < table.loc[0, "coherence_ratio"]


# --- Visual test --------------------------------------------------------------------


def synthetic_embeddings(n_per=150, dim=20, separable=(0, 1), K=4, seed=0):
    """Clusters in ``separable`` have their own mean; the others share one distribution."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(K):
        mean = np.zeros(dim)
        if c in separable:
            mean[c] = 6.0
        X.append(rng.standard_normal((n_per, dim)) + mean)
        y.append(np.full(n_per, c))
    return np.vstack(X), np.concatenate(y)


def test_visual_test_separable_vs_not():
    # Clusters 0 and 1 differ in the embedding; 2 and 3 have the same distribution.
    E, y = synthetic_embeddings()
    table, overall, cm = visual_test(E, y, 4, folds=5, n_boot=300, seed=0)
    sep, mixed = table.iloc[:2], table.iloc[2:]
    assert (sep["recall"] > 0.95).all() and (sep["label"] == "visual").all()
    # 2 and 3 can only be told apart by chance: recall near 1/2 (chance within the pair),
    # each mostly confused with the other, and never labeled visual.
    assert mixed["recall"].between(0.3, 0.7).all()
    assert list(mixed["most_confused_with"]) == [3, 2]
    assert (mixed["label"] != "visual").all()
    assert cm.shape == (4, 4) and cm.sum() == len(y)


def test_visual_test_near_chance_when_nothing_is_visual():
    E, y = synthetic_embeddings(n_per=200, separable=(), K=4, seed=1)
    table, overall, _ = visual_test(E, y, 4, folds=5, n_boot=300, seed=0)
    assert table["recall"].between(0.25 - 0.1, 0.25 + 0.1).all()
    assert (table["label"] != "visual").all()
    assert abs(overall["balanced_accuracy"] - 0.25) < 0.08


def test_shuffled_control_stays_near_chance():
    E, y = synthetic_embeddings(separable=(0, 1, 2, 3))  # every cluster separable
    table, overall, _ = visual_test(E, y, 4, folds=5, n_boot=200, seed=0)
    assert overall["balanced_accuracy"] > 0.95
    assert abs(overall["balanced_accuracy_shuffled"] - 0.25) < 0.08
    assert table["recall_shuffled"].between(0.25 - 0.12, 0.25 + 0.12).all()


def test_bootstrap_interval_contains_true_recall():
    # Simulated clusters with true recall 0.7: the 95% interval should contain
    # 0.7 in about 95% of simulations.
    rng = np.random.default_rng(0)
    true_recall, n_sims = 0.7, 300
    hits = 0
    for _ in range(n_sims):
        correct = rng.random(200) < true_recall
        lo, hi = bootstrap_interval(correct, 1000, rng)
        hits += lo <= true_recall <= hi
    assert 0.9 <= hits / n_sims <= 0.99


def test_visual_label_rule():
    assert (VISUAL_LOWER, NOT_VISUAL_UPPER) == (0.6, 0.3)  # fixed in advance
    assert visual_label(0.61, 0.8) == "visual"
    assert visual_label(0.6, 0.8) == "mixed"  # lower end must be ABOVE 0.6
    assert visual_label(0.1, 0.29) == "not visual"
    assert visual_label(0.1, 0.3) == "mixed"
    assert visual_label(0.35, 0.55) == "mixed"
