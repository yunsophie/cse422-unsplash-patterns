"""Decomposition methods. Each ``fit(A, k, seed)`` returns a Decomposition.

    from src.decompose import METHODS
    decomp = METHODS["svd"](A, k=30, seed=0)
"""

from src.decompose import pca, svd
from src.decompose.base import Decomposition, load, save, top_svd

METHODS = {"svd": svd.fit, "pca": pca.fit}

__all__ = ["METHODS", "Decomposition", "load", "save", "top_svd"]
