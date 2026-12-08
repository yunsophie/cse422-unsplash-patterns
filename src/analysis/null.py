"""Stage 3: comparison against noise (parallel analysis with shuffled matrices).

Pipeline role: used by scripts/03_analyze.py (summary.txt, comparison.txt,
null_comparison.png), which passes each method's fit function. Imports
bipartite_components from src/matrix.py.

  shuffle_matrix     a random 0/1 matrix with exactly the same photo counts and
                     collection sizes as A
  null_spectrum      singular values of ``fit`` on n_null shuffled matrices
  parallel_analysis  which real components are above noise: component i is
                     above noise if its singular value is larger than the
                     maximum i-th singular value over all shuffles

How shuffle_matrix works: randomly permute the collection index across all
the 1s (each 1 keeps its photo). That keeps every photo's count and every
collection's size, but some photos land in the same collection twice.
Merging those duplicates would lower the counts of exactly the most popular
photos and largest collections (on the real data: ~0.6% of the 1s, ~11% of
photos, one collection losing 846 photos). So each duplicate is instead
repaired: its collection is swapped with that of another random 1, when the
swap creates no new duplicate, until none are left. Every row and column
count is then exactly preserved and no 1s are lost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.matrix import bipartite_components


def shuffle_matrix(A: sp.spmatrix, rng: np.random.Generator,
                   max_tries: int | None = None) -> tuple[sp.csr_matrix, dict]:
    """Random 0/1 matrix with the same row sums (photo counts) and column sums.

    Returns ``(B, info)`` with info = {"duplicates_repaired": number of 1s
    that first landed on an existing pair, "frac_lost": fraction of 1s lost
    (0.0 once every duplicate is repaired)}. Raises RuntimeError if the
    duplicates cannot be repaired within ``max_tries`` swap attempts.
    """
    A = sp.coo_matrix(A)
    n, m = A.shape
    rows = A.row.astype(np.int64)
    cols = rng.permutation(A.col.astype(np.int64))
    keys = rows * m + cols
    uniq, first, counts = np.unique(keys, return_index=True, return_counts=True)
    is_dup = np.ones(len(keys), dtype=bool)
    is_dup[first] = False
    dups = np.flatnonzero(is_dup)
    count = dict(zip(uniq.tolist(), counts.tolist()))

    tries, limit = 0, max_tries or 1000 * len(dups) + 100_000
    for e in dups:
        while True:
            tries += 1
            if tries > limit:
                raise RuntimeError("could not repair duplicate pairs while shuffling")
            f = int(rng.integers(len(keys)))
            ke_new = int(rows[e] * m + cols[f])
            kf_new = int(rows[f] * m + cols[e])
            if ke_new == kf_new or ke_new in count or kf_new in count:
                continue  # the swap would create a duplicate
            for old in (int(keys[e]), int(keys[f])):
                count[old] -= 1
                if count[old] == 0:
                    del count[old]
            count[ke_new] = count[kf_new] = 1
            cols[e], cols[f] = cols[f], cols[e]
            keys[e], keys[f] = ke_new, kf_new
            break

    B = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m))
    B.sum_duplicates()
    lost = 1.0 - B.nnz / len(rows)
    B.data[:] = 1.0
    return B, {"duplicates_repaired": int(len(dups)), "frac_lost": float(lost)}


def _largest_component(B: sp.csr_matrix) -> tuple[sp.csr_matrix, int]:
    """Keep the largest connected component; also return the number of components."""
    n_comp, pl, cl = bipartite_components(B)
    if n_comp == 1:
        return B, 1
    sizes = np.bincount(np.concatenate([pl, cl]), minlength=n_comp)
    big = int(np.argmax(sizes))
    return B[pl == big][:, cl == big].tocsr(), n_comp


@dataclass
class NullResult:
    """Singular values of the shuffled matrices, and what happened in each shuffle."""

    s: np.ndarray  # (n_null, k)
    shuffles: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def null_max(self) -> np.ndarray:
        return self.s.max(axis=0)


def null_spectrum(A: sp.spmatrix, fit: Callable, k: int, n_null: int = 10,
                  seed: int = 0) -> NullResult:
    """Fit ``fit`` on ``n_null`` shuffled versions of A; return their singular values.

    Shuffle t uses the random generator seeded with (seed, t), so every
    method sees the same shuffled matrices. If a shuffled matrix is not
    connected, its largest component is used, and this is recorded in
    ``shuffles[t]["components"]``.
    """
    t0 = time.perf_counter()
    S, info = np.empty((n_null, k)), []
    for t in range(n_null):
        B, sh = shuffle_matrix(A, np.random.default_rng([seed, t]))
        B, n_comp = _largest_component(B)
        sh.update({"components": n_comp, "shape": list(B.shape)})
        S[t] = fit(B, k, seed).s
        info.append(sh)
    return NullResult(S, info, time.perf_counter() - t0)


def parallel_analysis(s: np.ndarray, null: NullResult, n_trivial: int) -> tuple[pd.DataFrame, dict]:
    """Compare real singular values with the null maximum at each rank.

    Returns a table (component, singular_value, null_max, null_mean,
    above_noise, trivial) and a dict with ``n_above`` (non-trivial
    components above noise) and ``n_leading`` (how many non-trivial
    components in a row, starting from the first, are above noise).
    """
    k = len(s)
    table = pd.DataFrame({
        "component": np.arange(1, k + 1),
        "singular_value": s,
        "null_max": null.null_max[:k],
        "null_mean": null.s.mean(axis=0)[:k],
        "above_noise": s > null.null_max[:k],
        "trivial": np.arange(k) < n_trivial,
    })
    above = table.loc[~table["trivial"], "above_noise"].to_numpy()
    n_leading = int(np.argmin(above)) if not above.all() else len(above)
    return table, {"n_above": int(above.sum()), "n_leading": n_leading}
