"""Stage 3: degree-adjusted scores, row-normalized scores, and effective sizes.

Pipeline role: used by scripts/03_analyze.py, popularity.py and stability.py.
Imports Decomposition from src/decompose/base.py.

Why adjust: in the normalized methods, the raw photo scores U[:, j] are
scaled by sqrt(photo count) (that is what D_p^(-1/2) on the left does to the
singular vectors), so raw scores are partly a popularity measure by
construction. Dividing each photo's row by sqrt(count) undoes that:

    method           photo rows divided by      collection rows divided by
    svd              sqrt(photo count)          sqrt(collection size)
    pca-normalized   sqrt(photo count)          sqrt(collection size)
    svd-reg          sqrt(photo count + tau_p)  sqrt(collection size + tau_c)
    pca              (unchanged)                (unchanged)

  degree_adjusted              photo scores (n_photos x k), adjusted as above
  degree_adjusted_collections  collection scores (n_collections x k), adjusted
  row_normalized               first m non-trivial columns, each photo's row
                               scaled to unit length (for clustering later)
  effective_size               participation ratio (sum v^2)^2 / sum v^4: the
                               effective number of entries a vector involves
  effective_sizes              effective photo and collection counts for the
                               first non-trivial components (degree-adjusted)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.decompose.base import Decomposition

#: Methods whose scores are rescaled, and the extra key holding their tau (if any).
_SCALED = {"svd": None, "pca-normalized": None, "svd-reg": ("tau_p", "tau_c")}
_UNSCALED = {"pca"}


def _divisors(decomp: Decomposition, degrees: np.ndarray, side: int) -> np.ndarray | None:
    """sqrt(degree [+ tau]) for each photo (side 0) or collection (side 1); None = no scaling."""
    if decomp.method in _UNSCALED:
        return None
    if decomp.method not in _SCALED:
        raise ValueError(f"no degree adjustment defined for method {decomp.method!r}")
    taus = _SCALED[decomp.method]
    tau = float(decomp.extra[taus[side]]) if taus else 0.0
    d = np.asarray(degrees, dtype=float) + tau
    return np.sqrt(np.where(d > 0, d, 1.0))


def degree_adjusted(decomp: Decomposition, A: sp.spmatrix) -> np.ndarray:
    """Photo scores with the degree scaling removed (see the module docstring).

    ``A`` is the matrix the decomposition was fit on (its row sums are the
    photo counts). Returns an (n_photos, k) array; for pca, U unchanged.
    """
    div = _divisors(decomp, np.asarray(A.sum(axis=1)).ravel(), 0)
    return decomp.U if div is None else decomp.U / div[:, None]


def degree_adjusted_collections(decomp: Decomposition, A: sp.spmatrix) -> np.ndarray:
    """Collection scores (Vt transposed, n_collections x k) with the degree scaling removed."""
    div = _divisors(decomp, np.asarray(A.sum(axis=0)).ravel(), 1)
    V = decomp.Vt.T
    return V if div is None else V / div[:, None]


def row_normalized(scores: np.ndarray, m: int, n_trivial: int = 0) -> np.ndarray:
    """First ``m`` non-trivial columns of ``scores``, each row scaled to unit length.

    Rows that are all zero stay zero.
    """
    X = np.asarray(scores)[:, n_trivial:n_trivial + m]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)


def effective_size(v: np.ndarray) -> float:
    """Participation ratio (sum v_i^2)^2 / sum v_i^4.

    1 for a vector with a single nonzero entry; n for a vector whose n entries
    all have the same magnitude. Does not depend on the vector's scale.
    """
    sq = np.asarray(v, dtype=float) ** 2
    denom = (sq ** 2).sum()
    return float(sq.sum() ** 2 / denom) if denom > 0 else 0.0


def effective_sizes(decomp: Decomposition, A: sp.spmatrix, n_components: int = 10) -> pd.DataFrame:
    """Effective number of photos and collections for the first non-trivial components.

    Computed on degree-adjusted scores. Component numbers are 1-based and
    count trivial components.
    """
    U = degree_adjusted(decomp, A)
    V = degree_adjusted_collections(decomp, A)
    rows = [{"component": j + 1,
             "eff_photos": effective_size(U[:, j]),
             "eff_collections": effective_size(V[:, j])}
            for j in decomp.nontrivial(n_components)]
    return pd.DataFrame(rows, columns=["component", "eff_photos", "eff_collections"])
