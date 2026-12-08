"""Stage 2 method "svd": truncated SVD of the normalized matrix.

Pipeline role: METHODS["svd"] in src/decompose/__init__.py. Uses top_svd and
Decomposition from base.py.

  normalize(A)        returns M = D_p^(-1/2) A D_c^(-1/2)
  fit(A, k, seed)     top-k SVD of M -> Decomposition with n_trivial = 1 and
                      extra = {"share": s^2 / ||M||_F^2, "frobenius_sq": ||M||_F^2}

D_p holds each photo's number of collections (row sums of A) and D_c each
collection's number of photos (column sums). Dividing by them keeps popular
photos and huge collections from taking over the top components; it is the
same normalization spectral clustering uses.

The top singular value of M is exactly 1 on a connected graph, with U[:, 0]
proportional to sqrt(photo counts). That component only reflects popularity,
so n_trivial = 1 and analysis starts at component 2.

(Moved from src/svd_patterns.py: normalize and the SVD call.)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.decompose.base import Decomposition, top_svd


def normalize(A: sp.spmatrix) -> sp.csr_matrix:
    """Return D_p^(-1/2) A D_c^(-1/2).

    Empty rows or columns (degree 0) are left as zeros instead of dividing by 0.
    """
    A = sp.csr_matrix(A, dtype=float)
    dp = np.asarray(A.sum(axis=1)).ravel()
    dc = np.asarray(A.sum(axis=0)).ravel()
    inv_p = np.divide(1.0, np.sqrt(dp), out=np.zeros_like(dp), where=dp > 0)
    inv_c = np.divide(1.0, np.sqrt(dc), out=np.zeros_like(dc), where=dc > 0)
    return (sp.diags(inv_p) @ A @ sp.diags(inv_c)).tocsr()


def fit(A: sp.spmatrix, k: int, seed: int = 0) -> Decomposition:
    """Top-k SVD of the normalized matrix D_p^(-1/2) A D_c^(-1/2).

    ``extra["share"]`` is each component's share of ||M||_F^2 (sigma^2 / total).
    """
    M = normalize(A)
    U, s, Vt = top_svd(M, k, seed)
    total = float((M.data ** 2).sum())
    return Decomposition(
        method="svd",
        U=U,
        s=s,
        Vt=Vt,
        n_trivial=1,
        extra={"share": s ** 2 / total, "frobenius_sq": total},
    )
