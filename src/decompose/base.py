"""Stage 2 pieces every method shares: the result type, truncated SVD, save/load.

Pipeline role: imported by every method module (svd, svd_reg, pca,
pca_normalized), and by every module in
src/analysis/ (for the Decomposition type). Imports nothing from the project.

  Decomposition  dataclass holding one method's result: method name,
                 U (photos x k), s (k), Vt (k x collections), n_trivial (how
                 many leading components analysis should skip), and extra
                 (method-specific numbers or arrays). nontrivial(n) gives the
                 indices of the first n components analysis should use.
  top_svd        truncated SVD using scipy.sparse.linalg.svds (ARPACK). It
                 computes only the top k singular triplets, which are exact to
                 machine precision (the same as the first k of a full SVD).
                 Seeded start vector (repeatable results), sorted largest
                 first, and a sign convention (the largest-magnitude entry of
                 each U column is positive).
  save / load    one .npz file per Decomposition, without pickling

Rule for every method: take a matrix and return a Decomposition, with no file
reading and no cleaning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import svds

EXTRA_PREFIX = "extra__"


@dataclass
class Decomposition:
    """Top-k factorization M ~ U diag(s) Vt of some version of the matrix.

    Attributes:
        method: name of the method, e.g. "svd" or "pca".
        U: (n_photos, k) photo scores; each column has unit length.
        s: (k,) singular values, largest first.
        Vt: (k, n_collections) collection scores; each row has unit length.
        n_trivial: how many leading components to skip in analysis because
            they are not themes (e.g. 1 for normalized SVD, whose first
            component only reflects how many collections each photo is in).
        extra: method-specific values (numbers or arrays).
    """

    method: str
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    n_trivial: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.s)

    @property
    def n_photos(self) -> int:
        return self.U.shape[0]

    @property
    def n_collections(self) -> int:
        return self.Vt.shape[1]

    def nontrivial(self, n: int | None = None) -> list[int]:
        """0-based indices of the first ``n`` non-trivial components (all if None)."""
        idx = list(range(self.n_trivial, self.k))
        return idx if n is None else idx[:n]


def top_svd(M, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k singular triplets of a sparse matrix or LinearOperator.

    Runs ``scipy.sparse.linalg.svds`` (ARPACK) from a fixed start vector drawn
    with ``seed``, so repeated runs give the same result. Returns
    ``(U, s, Vt)`` sorted from largest to smallest singular value, with the
    sign of each component chosen so that the largest-magnitude entry of its
    U column is positive (U and Vt are flipped together, so U s Vt is unchanged).

    Raises ValueError unless 0 < k < min(M.shape), which ARPACK requires.
    """
    n, m = M.shape
    if not 0 < k < min(n, m):
        raise ValueError(f"k must satisfy 0 < k < min(shape) = {min(n, m)}; got k={k}")
    v0 = np.random.default_rng(seed).standard_normal(min(n, m))
    U, s, Vt = svds(M, k=k, v0=v0, solver="arpack")
    order = np.argsort(-s)
    U, s, Vt = U[:, order], s[order], Vt[order]
    peak = np.abs(U).argmax(axis=0)
    signs = np.sign(U[peak, np.arange(k)])
    signs[signs == 0] = 1.0
    return U * signs, s, Vt * signs[:, None]


def save(decomp: Decomposition, path: str | Path) -> None:
    """Save a Decomposition to a ``.npz`` file (no pickling)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "method": np.array(decomp.method),
        "U": decomp.U,
        "s": decomp.s,
        "Vt": decomp.Vt,
        "n_trivial": np.array(decomp.n_trivial),
    }
    for key, value in decomp.extra.items():
        arrays[EXTRA_PREFIX + key] = np.asarray(value)
    np.savez(path, **arrays)


def load(path: str | Path) -> Decomposition:
    """Load a Decomposition written by :func:`save`."""
    with np.load(Path(path), allow_pickle=False) as f:
        extra = {}
        for key in f.files:
            if key.startswith(EXTRA_PREFIX):
                value = f[key]
                extra[key[len(EXTRA_PREFIX):]] = value.item() if value.ndim == 0 else value
        return Decomposition(
            method=str(f["method"]),
            U=f["U"],
            s=f["s"],
            Vt=f["Vt"],
            n_trivial=int(f["n_trivial"]),
            extra=extra,
        )
