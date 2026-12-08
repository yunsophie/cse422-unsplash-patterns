"""Tests for stage 2: src/decompose/ (svd.py, pca.py, base.py; svd-reg and
pca-normalized are covered in test_checks.py).

Covers PCA against numpy's SVD of the dense centered matrix, the PCA
LinearOperator, normalized SVD against dense numpy, the top singular value
of 1, output shapes, ordering and the sign convention for both methods,
repeatable results, a gap after planted groups, and save/load.
"""

import numpy as np
import pytest

from conftest import is_connected
from src.decompose import METHODS, load, save
from src.decompose import pca, svd
from src.decompose.base import top_svd


def test_pca_matches_dense_centered_svd(random_01):
    A = random_01
    k = 10
    d = pca.fit(A, k, seed=0)
    dense = A.toarray()
    centered = dense - dense.mean(axis=0, keepdims=True)
    expected = np.linalg.svd(centered, compute_uv=False)[:k]
    np.testing.assert_allclose(d.s, expected, rtol=0, atol=1e-8)
    assert d.extra["total_variance"] == pytest.approx((centered ** 2).sum(), abs=1e-8)
    np.testing.assert_allclose(d.extra["variance_explained"],
                               expected ** 2 / (centered ** 2).sum(), atol=1e-10)
    assert d.n_trivial == 1  # component 1 is the popularity component


def test_pca_operator_matches_dense_products(random_01):
    op, _ = pca.centered(random_01)
    dense = random_01.toarray()
    centered = dense - dense.mean(axis=0)
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(40), rng.standard_normal(60)
    np.testing.assert_allclose(op.matvec(x), centered @ x, atol=1e-12)
    np.testing.assert_allclose(op.rmatvec(y), centered.T @ y, atol=1e-12)


def test_svd_top_singular_value_is_one(planted):
    A, _ = planted
    assert is_connected(A)
    d = svd.fit(A, 6, seed=0)
    assert d.s[0] == pytest.approx(1.0, abs=1e-10)
    assert d.n_trivial == 1
    dp = np.asarray(A.sum(axis=1)).ravel()
    assert np.corrcoef(d.U[:, 0], np.sqrt(dp))[0, 1] > 0.999999


def test_svd_matches_dense_normalized(random_01):
    dense = random_01.toarray()
    N = dense / np.sqrt(np.outer(dense.sum(1), dense.sum(0)))
    d = svd.fit(random_01, 8, seed=0)
    np.testing.assert_allclose(d.s, np.linalg.svd(N, compute_uv=False)[:8], atol=1e-10)


@pytest.mark.parametrize("method", ["svd", "pca"])
def test_shapes_order_and_sign_convention(method, random_01):
    A, k = random_01, 7
    d = METHODS[method](A, k, 0)
    assert d.method == method
    assert d.U.shape == (60, k) and d.s.shape == (k,) and d.Vt.shape == (k, 40)
    assert np.all(np.diff(d.s) <= 1e-12)  # largest first
    np.testing.assert_allclose(d.U.T @ d.U, np.eye(k), atol=1e-8)
    np.testing.assert_allclose(d.Vt @ d.Vt.T, np.eye(k), atol=1e-8)
    for j in range(k):
        peak = np.abs(d.U[:, j]).argmax()
        assert d.U[peak, j] > 0  # sign convention
    # U and Vt were flipped together: M^T u_j = s_j v_j for the method's matrix M
    if method == "svd":
        MT_U = svd.normalize(A).T @ d.U
    else:
        op, _ = pca.centered(A)
        MT_U = np.column_stack([op.rmatvec(d.U[:, j]) for j in range(k)])
    np.testing.assert_allclose(MT_U, d.Vt.T * d.s, atol=1e-8)


@pytest.mark.parametrize("method", ["svd", "pca"])
def test_fit_is_deterministic(method, random_01):
    d1 = METHODS[method](random_01, 5, 3)
    d2 = METHODS[method](random_01, 5, 3)
    np.testing.assert_array_equal(d1.U, d2.U)
    np.testing.assert_array_equal(d1.s, d2.s)


def test_planted_groups_give_a_gap(planted):
    # 4 hidden groups -> svd components 2-4 (indices 1-3) are near 1,
    # clearly above component 5 (index 4).
    A, _ = planted
    d = svd.fit(A, 8, seed=0)
    assert d.s[1:4].min() > 0.9
    assert d.s[1:4].min() - d.s[4] > 0.3


def test_top_svd_rejects_bad_k(random_01):
    with pytest.raises(ValueError, match="k must satisfy"):
        top_svd(random_01, 40, 0)


@pytest.mark.parametrize("method", ["svd", "pca"])
def test_save_load_roundtrip(method, random_01, tmp_path):
    d = METHODS[method](random_01, 5, 0)
    save(d, tmp_path / f"{method}.npz")
    L = load(tmp_path / f"{method}.npz")
    assert L.method == d.method and L.n_trivial == d.n_trivial
    for name in ("U", "s", "Vt"):
        np.testing.assert_array_equal(getattr(L, name), getattr(d, name))
    assert L.extra.keys() == d.extra.keys()
    for key in d.extra:
        np.testing.assert_array_equal(L.extra[key], d.extra[key])
