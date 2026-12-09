"""Stage 2 method "pca": truncated PCA of the raw 0/1 matrix.

Pipeline role: METHODS["pca"] in src/decompose/__init__.py. Uses top_svd and
Decomposition from base.py.

  centered(A)       the column-centered matrix A - 1 mu^T as a LinearOperator,
                    plus its total variance
  fit(A, k, seed)   top-k SVD of the centered matrix -> Decomposition with
                    n_trivial = 1 and extra = {"variance_explained":
                    s^2 / total, "total_variance": total}

PCA subtracts each column's mean (each collection's share of photos), then
takes the top singular vectors. Subtracting the mean would make every entry
nonzero (a dense ~22,700 x 109,000 matrix, about 20 GB), so svds is given a
LinearOperator that multiplies by the centered matrix without building it:

    (A - 1 mu^T) x    = A x   - 1 (mu . x)
    (A - 1 mu^T)^T y  = A^T y - mu (1 . y)

``n_trivial = 1``: component 1 is a popularity component, not a theme. On the
real data it correlates 0.94 with photo count, and its singular value (95.5)
is below the noise maximum at rank 1 (117.7): in shuffled matrices with the
same counts, popularity is the only structure and forms an even larger first
component. Analysis therefore starts at component 2, as for svd.

(Moved from src/pca.py: the centered LinearOperator. Unlike that script, this
centers the raw matrix A, not the normalized one; centering the normalized
matrix is the separate method "pca-normalized".)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from src.decompose.base import Decomposition, top_svd


def centered(A: sp.spmatrix) -> tuple[LinearOperator, float]:
    """Return the column-centered matrix as a LinearOperator, and its total variance.

    The total is the sum of squared entries of the centered matrix:
    sum(A^2) - n_photos * sum(mu^2). For a 0/1 matrix, sum(A^2) is the
    number of 1s.
    """
    A = sp.csr_matrix(A, dtype=float)
    n, m = A.shape
    mu = np.asarray(A.mean(axis=0)).ravel()
    ones = np.ones(n)
    AT = A.T.tocsr()

    def matvec(x):
        x = np.ravel(x)
        return A @ x - ones * (mu @ x)

    def rmatvec(y):
        y = np.ravel(y)
        return AT @ y - mu * y.sum()

    op = LinearOperator((n, m), matvec=matvec, rmatvec=rmatvec, dtype=float)
    total = float((A.data ** 2).sum() - n * (mu ** 2).sum())
    return op, total


def fit(A: sp.spmatrix, k: int, seed: int = 0) -> Decomposition:
    """Top-k PCA of A (columns centered), without building a dense matrix.

    ``extra["variance_explained"]`` is s^2 / total variance.
    """
    op, total = centered(A)
    U, s, Vt = top_svd(op, k, seed)
    return Decomposition(
        method="pca",
        U=U,
        s=s,
        Vt=Vt,
        n_trivial=1,
        extra={"variance_explained": s ** 2 / total, "total_variance": total},
    )
