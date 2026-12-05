"""Stage 2 method "pca-normalized": PCA of the normalized matrix.

Pipeline role: METHODS["pca-normalized"] in src/decompose/__init__.py. Uses
svd.normalize, pca.centered, top_svd and Decomposition.

  fit(A, k, seed)   top-k SVD of the column-centered normalized matrix
                    M - 1 mu^T, where M = D_p^(-1/2) A D_c^(-1/2)
                    -> Decomposition with n_trivial = 0 and
                    extra = {"variance_explained": s^2 / total,
                    "total_variance": total}

This is the variant in the original src/pca.py. Comparing it with the other
methods separates the two steps: against "pca" it shows the effect of
normalizing, and against "svd" the effect of centering. Centering is done
with the same LinearOperator as pca.py, so the dense matrix is never built.

For degree-adjusted scores (src/analysis/scores.py), photo scores are divided
by sqrt(photo count), as for "svd".
"""

from __future__ import annotations

import scipy.sparse as sp

from src.decompose.base import Decomposition, top_svd
from src.decompose.pca import centered
from src.decompose.svd import normalize


def fit(A: sp.spmatrix, k: int, seed: int = 0) -> Decomposition:
    """Top-k PCA of D_p^(-1/2) A D_c^(-1/2) (columns centered), without a dense matrix."""
    op, total = centered(normalize(A))
    U, s, Vt = top_svd(op, k, seed)
    return Decomposition(
        method="pca-normalized",
        U=U,
        s=s,
        Vt=Vt,
        n_trivial=0,
        extra={"variance_explained": s ** 2 / total, "total_variance": total},
    )
