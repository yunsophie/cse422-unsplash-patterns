"""Stage 2: the decomposition methods, all with the same interface.

Pipeline role: scripts/decompose.py fits each method on the cleaned matrix;
scripts/analyze.py passes the fit functions to the stability check, which
refits them on random halves of the data.

  base.py   Decomposition (the result every method returns), top_svd (the
            shared truncated-SVD helper), save/load (.npz files)
  svd.py    normalized SVD: top k of D_p^-1/2 A D_c^-1/2   (n_trivial = 1)
  pca.py    PCA: top k of A with its columns centered        (n_trivial = 0)

METHODS maps each method name to its function fit(A, k, seed) -> Decomposition.
To add a method, write a module with such a fit function and add it to METHODS.

Example::

    from src.decompose import METHODS
    decomp = METHODS["svd"](A, k=30, seed=0)
"""

from src.decompose import pca, svd
from src.decompose.base import Decomposition, load, save, top_svd

METHODS = {"svd": svd.fit, "pca": pca.fit}

__all__ = ["METHODS", "Decomposition", "load", "save", "top_svd"]
