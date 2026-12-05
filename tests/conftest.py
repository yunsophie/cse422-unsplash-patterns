"""Shared test helpers: small random and planted 0/1 matrices.

  planted_matrix   0/1 matrix with hidden groups of photos and collections
  is_connected     whether the photo-collection graph is connected
  random_01        fixture: 60 x 40 random 0/1 matrix, no empty rows/columns
  planted          fixture: 80 x 60 planted matrix with 4 groups

Run all tests from the project root with:  conda run -n cse422 pytest
"""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def planted_matrix(n_groups=4, photos_per=20, colls_per=15, p_in=0.7, p_out=0.01, seed=0):
    """0/1 matrix with ``n_groups`` hidden groups of photos and collections.

    Photos in group g are mostly saved to collections in group g (probability
    ``p_in``) and rarely to others (``p_out``). Returns (A, photo_group).
    """
    rng = np.random.default_rng(seed)
    pg = np.repeat(np.arange(n_groups), photos_per)
    cg = np.repeat(np.arange(n_groups), colls_per)
    prob = np.where(pg[:, None] == cg[None, :], p_in, p_out)
    A = (rng.random(prob.shape) < prob).astype(float)
    return sp.csr_matrix(A), pg


def is_connected(A) -> bool:
    n, m = A.shape
    r, c = A.nonzero()
    B = sp.csr_matrix((np.ones(len(r)), (r, n + c)), shape=(n + m, n + m))
    return connected_components(B, directed=False)[0] == 1


@pytest.fixture
def random_01():
    """60 x 40 random 0/1 matrix with no empty rows or columns."""
    rng = np.random.default_rng(42)
    A = (rng.random((60, 40)) < 0.2).astype(float)
    A[np.arange(60), rng.integers(0, 40, 60)] = 1.0
    A[rng.integers(0, 60, 40), np.arange(40)] = 1.0
    return sp.csr_matrix(A)


@pytest.fixture
def planted():
    A, groups = planted_matrix()
    assert is_connected(A)
    assert A.getnnz(axis=1).min() > 0 and A.getnnz(axis=0).min() > 0
    return A, groups
