"""Tests for the analysis checks: noise comparison, subspace stability,
degree-adjusted scores and effective sizes, and the methods svd-reg and
pca-normalized.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from conftest import planted_matrix
from src.analysis.null import null_spectrum, parallel_analysis, shuffle_matrix
from src.analysis.scores import (
    degree_adjusted,
    effective_size,
    effective_sizes,
    row_normalized,
)
from src.analysis.stability import subspace_cosines, subspace_stability
from src.config import METHOD_CHOICES
from src.decompose import METHODS, get_fit

# --- Noise comparison -----------------------------------------------------------


@pytest.mark.parametrize("density", [0.15, 0.5])
def test_shuffle_preserves_counts_exactly(density):
    rng = np.random.default_rng(0)
    A = sp.csr_matrix((rng.random((40, 30)) < density).astype(float))
    B, info = shuffle_matrix(A, np.random.default_rng(1))
    np.testing.assert_array_equal(np.asarray(B.sum(axis=1)).ravel(),
                                  np.asarray(A.sum(axis=1)).ravel())  # photo counts
    np.testing.assert_array_equal(np.asarray(B.sum(axis=0)).ravel(),
                                  np.asarray(A.sum(axis=0)).ravel())  # collection sizes
    assert set(np.unique(B.toarray())) <= {0.0, 1.0}
    assert B.nnz == A.nnz and info["frac_lost"] == 0.0
    if density == 0.5:
        assert info["duplicates_repaired"] > 0  # the repair path was used
    assert (B != A).nnz > 0  # actually shuffled


def test_shuffle_is_reproducible():
    A, _ = planted_matrix()
    B1, _ = shuffle_matrix(A, np.random.default_rng(7))
    B2, _ = shuffle_matrix(A, np.random.default_rng(7))
    assert (B1 != B2).nnz == 0


def test_null_comparison_finds_planted_components():
    # 4 planted groups -> 3 non-trivial svd components above noise.
    A, _ = planted_matrix()
    svd = get_fit("svd")
    d = svd(A, 10, 0)
    null = null_spectrum(A, svd, 10, n_null=10, seed=0)
    table, summary = parallel_analysis(d.s, null, d.n_trivial)
    assert summary["n_above"] == 3 and summary["n_leading"] == 3
    assert list(table.loc[table["above_noise"], "component"]) == [2, 3, 4]
    assert null.s.shape == (10, 10)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_null_comparison_on_pure_noise(seed):
    # A shuffled matrix with the same counts has no structure. With 10
    # shuffles each rank has about a 1-in-11 chance of a false "above noise",
    # so the total can occasionally be 2; the leading run should be 0 or 1.
    A, _ = planted_matrix(seed=seed)
    N, _ = shuffle_matrix(A, np.random.default_rng(100 + seed))
    svd = get_fit("svd")
    d = svd(N, 10, 0)
    _, summary = parallel_analysis(d.s, null_spectrum(N, svd, 10, n_null=10, seed=0),
                                   d.n_trivial)
    assert summary["n_leading"] <= 1
    assert summary["n_above"] <= 2


# --- Subspace stability -----------------------------------------------------------


def test_same_subspace_different_bases_gives_cosines_of_one():
    # The case the single-vector check gets wrong: two different orthonormal
    # bases of the same subspace. Single vectors match poorly; the spans match.
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((60, 4)))[0]
    R = np.linalg.qr(rng.standard_normal((4, 4)))[0]  # random rotation
    Q2 = Q @ R
    np.testing.assert_allclose(subspace_cosines(Q, Q2), np.ones(4), atol=1e-10)
    single = np.abs(Q.T @ Q2).max(axis=1)  # best single-vector |cosine|
    assert single.min() < 0.99
    # different subspaces: smaller cosines
    other = np.linalg.qr(rng.standard_normal((60, 4)))[0]
    assert subspace_cosines(Q, other).mean() < 0.5


@pytest.mark.parametrize("method", list(METHODS))
def test_subspace_stability_runs_for_every_method(method):
    A, _ = planted_matrix()
    res = subspace_stability(A, get_fit(method), m_values=(2, 3, 50), n_splits=2, seed=0)
    t = res.table
    assert list(t["m"]) == [2, 3]  # m = 50 is more than the halves allow: skipped
    assert t["mean_cos"].between(0, 1 + 1e-9).all()
    assert (t["n_splits"] == 2).all()


def test_planted_subspace_is_stable():
    A, _ = planted_matrix()
    t = subspace_stability(A, get_fit("svd"), m_values=(3,), n_splits=3, seed=0).table
    assert t["mean_cos"].iloc[0] > 0.9


# --- Scores and effective size ----------------------------------------------------


def test_effective_size():
    assert effective_size(np.array([0, 0, 3.0, 0])) == pytest.approx(1.0)
    assert effective_size(np.full(50, 0.2)) == pytest.approx(50.0)
    assert effective_size(-np.full(50, 0.2)) == pytest.approx(50.0)
    assert effective_size(np.array([1.0, 1.0, 0, 0])) == pytest.approx(2.0)


def test_degree_adjusted_by_method(random_01):
    A = random_01
    dp = np.asarray(A.sum(axis=1)).ravel()
    for method in ("svd", "pca-normalized"):
        d = get_fit(method)(A, 5, 0)
        np.testing.assert_allclose(degree_adjusted(d, A), d.U / np.sqrt(dp)[:, None])
    d = get_fit("svd-reg", 1.0)(A, 5, 0)
    np.testing.assert_allclose(degree_adjusted(d, A),
                               d.U / np.sqrt(dp + d.extra["tau_p"])[:, None])
    d = get_fit("pca")(A, 5, 0)
    np.testing.assert_array_equal(degree_adjusted(d, A), d.U)


def test_svd_adjusted_first_component_is_constant(planted):
    # For svd, U[:, 0] is proportional to sqrt(count), so dividing by
    # sqrt(count) leaves a constant vector: effective size = all photos.
    A, _ = planted
    d = get_fit("svd")(A, 5, 0)
    adj = degree_adjusted(d, A)[:, 0]
    np.testing.assert_allclose(adj / adj[0], np.ones(A.shape[0]), atol=1e-8)
    assert effective_size(adj) == pytest.approx(A.shape[0])
    assert len(effective_sizes(d, A, 3)) == 3


def test_row_normalized():
    X = np.array([[1.0, 3.0, 4.0], [5.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    R = row_normalized(X, m=2, n_trivial=1)
    np.testing.assert_allclose(R, [[0.6, 0.8], [0.0, 0.0], [0.0, 0.0]])


# --- svd-reg ----------------------------------------------------------------------


def tiny_group_matrix(seed=0):
    """4 large planted groups plus a tiny group (10 photos, 4 collections)
    attached to the rest by a single 1. Returns (A, rows of the tiny group)."""
    A, _ = planted_matrix(n_groups=4, photos_per=25, colls_per=15, p_in=0.5,
                          p_out=0.02, seed=seed)
    rng = np.random.default_rng(seed)
    T = (rng.random((10, 4)) < 0.8).astype(float)
    T[np.arange(10), rng.integers(0, 4, 10)] = 1.0
    n, m = A.shape
    D = np.zeros((n + 10, m + 4))
    D[:n, :m] = A.toarray()
    D[n:, m:] = T
    D[n, 0] = 1.0  # the only link to the large groups
    return sp.csr_matrix(D), np.arange(n, n + 10)


def tiny_group_rank(decomp, A, tiny) -> int:
    """Non-trivial rank (1 = first) of the component most concentrated on the tiny group."""
    U = degree_adjusted(decomp, A)
    idx = decomp.nontrivial()
    mass = [(U[tiny, j] ** 2).sum() / (U[:, j] ** 2).sum() for j in idx]
    return int(np.argmax(mass)) + 1


@pytest.mark.parametrize("seed", [0, 1])
def test_svd_reg_ranks_tiny_group_lower(seed):
    A, tiny = tiny_group_matrix(seed)
    rank_svd = tiny_group_rank(get_fit("svd")(A, 8, 0), A, tiny)
    rank_reg = tiny_group_rank(get_fit("svd-reg", 1.0)(A, 8, 0), A, tiny)
    assert rank_svd == 1  # plain svd: the tiny group is the top non-trivial component
    assert rank_reg > rank_svd


def test_svd_reg_matches_dense(random_01):
    D = random_01.toarray()
    dp, dc = D.sum(1), D.sum(0)
    R = D / np.sqrt(np.outer(dp + dp.mean(), dc + dc.mean()))
    d = get_fit("svd-reg", 1.0)(random_01, 8, 0)
    np.testing.assert_allclose(d.s, np.linalg.svd(R, compute_uv=False)[:8], atol=1e-10)
    assert d.extra["tau_p"] == pytest.approx(dp.mean())
    assert d.extra["tau_c"] == pytest.approx(dc.mean())
    assert d.n_trivial == 1 and d.s[0] < 1


# --- pca-normalized ---------------------------------------------------------------


def test_pca_normalized_matches_dense(random_01):
    D = random_01.toarray()
    N = D / np.sqrt(np.outer(D.sum(1), D.sum(0)))
    centered = N - N.mean(axis=0, keepdims=True)
    k = 10
    d = get_fit("pca-normalized")(random_01, k, 0)
    np.testing.assert_allclose(d.s, np.linalg.svd(centered, compute_uv=False)[:k], atol=1e-8)
    assert d.extra["total_variance"] == pytest.approx((centered ** 2).sum(), abs=1e-8)
    assert d.n_trivial == 0


def test_registry_matches_config():
    assert tuple(METHODS) == METHOD_CHOICES
