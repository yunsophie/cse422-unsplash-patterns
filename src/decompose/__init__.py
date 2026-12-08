"""Stage 2: the decomposition methods, all with the same interface.

Pipeline role: scripts/02_decompose.py fits each method on the cleaned matrix;
scripts/03_analyze.py passes the fit functions (get_fit) to the stability check,
which refits them on random halves of the data.

  base.py   Decomposition (the result every method returns), top_svd (the
            shared truncated-SVD helper), save/load (.npz files)

Each method module has fit(A, k, seed) -> Decomposition; METHODS maps the
method names to them. To add a method, write such a module and add it to
METHODS.

    svd             normalized SVD of D_p^-1/2 A D_c^-1/2              (n_trivial = 1)
    svd-reg         regularized: (D_p + tau_p)^-1/2 A (D_c + tau_c)^-1/2 (n_trivial = 1)
    pca             PCA of A (columns centered)                          (n_trivial = 1)
    pca-normalized  PCA of D_p^-1/2 A D_c^-1/2 (columns centered)        (n_trivial = 0)

Use get_fit(method, reg_scale) to get a fit function with the settings from
config.py (only svd-reg has an extra setting)::

    from src.decompose import get_fit
    decomp = get_fit("svd-reg", reg_scale=1.0)(A, 30, 0)
"""

from functools import partial

from src.decompose import pca, pca_normalized, svd, svd_reg
from src.decompose.base import Decomposition, load, save, top_svd

METHODS = {
    "svd": svd.fit,
    "svd-reg": svd_reg.fit,
    "pca": pca.fit,
    "pca-normalized": pca_normalized.fit,
}


def get_fit(method: str, reg_scale: float = 1.0):
    """The fit function for ``method``, with fit(A, k, seed) -> Decomposition."""
    if method == "svd-reg":
        return partial(svd_reg.fit, reg_scale=reg_scale)
    return METHODS[method]


__all__ = ["METHODS", "Decomposition", "get_fit", "load", "save", "top_svd"]
