"""Stage 2 method "svd-reg": regularized spectral SVD (Qin and Rohe, 2013).

Pipeline role: METHODS["svd-reg"] in src/decompose/__init__.py; use
get_fit("svd-reg", reg_scale) to pass the regularization setting from
config.py. Uses top_svd and Decomposition from base.py.

  regularized(A, reg_scale)   returns (M, tau_p, tau_c), where
                              M = (D_p + tau_p I)^(-1/2) A (D_c + tau_c I)^(-1/2)
  fit(A, k, seed, reg_scale)  top-k SVD of M -> Decomposition with n_trivial = 1
                              and extra = {"tau_p", "tau_c", "share",
                              "frobenius_sq"}

D_p holds photo counts (row sums of A) and D_c collection sizes (column sums).
tau_p is the mean photo count and tau_c the mean collection size, each times
reg_scale (config.py, default 1.0). Adding tau to every degree shrinks the
scores of low-degree photos and collections, so a tiny, nearly disconnected
group no longer produces a singular value close to 1 and a top component of
its own, as it can in plain normalized SVD.

The first component plays the same role as in "svd" (it mostly reflects
popularity), so n_trivial = 1. It is no longer exactly sqrt(photo counts),
and sigma_1 is below 1.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.decompose.base import Decomposition, top_svd


def regularized(A: sp.spmatrix, reg_scale: float = 1.0) -> tuple[sp.csr_matrix, float, float]:
    """Return (D_p + tau_p I)^(-1/2) A (D_c + tau_c I)^(-1/2), tau_p and tau_c."""
    A = sp.csr_matrix(A, dtype=float)
    dp = np.asarray(A.sum(axis=1)).ravel()
    dc = np.asarray(A.sum(axis=0)).ravel()
    tau_p = float(reg_scale * dp.mean())
    tau_c = float(reg_scale * dc.mean())
    M = sp.diags(1.0 / np.sqrt(dp + tau_p)) @ A @ sp.diags(1.0 / np.sqrt(dc + tau_c))
    return M.tocsr(), tau_p, tau_c


def fit(A: sp.spmatrix, k: int, seed: int = 0, reg_scale: float = 1.0) -> Decomposition:
    """Top-k SVD of the regularized normalized matrix."""
    M, tau_p, tau_c = regularized(A, reg_scale)
    U, s, Vt = top_svd(M, k, seed)
    total = float((M.data ** 2).sum())
    return Decomposition(
        method="svd-reg",
        U=U,
        s=s,
        Vt=Vt,
        n_trivial=1,
        extra={"tau_p": tau_p, "tau_c": tau_c, "reg_scale": float(reg_scale),
               "share": s ** 2 / total, "frobenius_sq": total},
    )
