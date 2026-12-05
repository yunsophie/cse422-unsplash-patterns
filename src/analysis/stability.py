"""Stage 3: split-half stability, i.e. do the components come back on independent data?

Pipeline role: used by scripts/analyze.py (stability.txt, summary.txt,
comparison.txt), which passes METHODS[method] as ``fit``, so the same code
works for every method. Imports Decomposition from src/decompose/base.py.

  split_half            split the collections into two random halves and keep
                        photos present in both
  best_matches          for each half-1 component, the best |cosine| match
                        among half-2 components
  split_half_stability  repeats this for n_splits seeds and averages
                        -> StabilityResult
  StabilityResult       table (one row per component) and the size of each split

Moved from the stability check in src/svd_patterns.py and src/pca.py, and
generalized to take the fit function as an argument.

For each split:
  1. Split the collections into two random halves.
  2. Keep only photos that are in at least one collection in *both* halves,
     so both halves have the same rows (then drop collections left empty).
  3. Call ``fit`` on each half.
  4. For each of the first non-trivial components of half 1, find the most
     similar non-trivial component of half 2, by |cosine| of the photo scores
     (U columns). 1 = the same pattern, ~0 = unrelated. The absolute value is
     used because a component and its sign-flipped version are the same.
The best-match similarities are then averaged over splits.

Caveat: this compares single vectors. When several components have nearly
equal singular values, each half can return a different rotation of them, so
their best-match cosines are low even if the space they span is stable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.decompose.base import Decomposition

FitFunction = Callable[[sp.spmatrix, int, int], Decomposition]


@dataclass
class StabilityResult:
    """Per-component stability, plus the size of each split.

    ``table`` has one row per checked component: ``component`` (1-based),
    ``mean_best_cos``, ``min_best_cos``, and ``matches`` (best-matching
    half-2 component in each split).
    """

    table: pd.DataFrame
    splits: list[dict] = field(default_factory=list)


def split_half(A: sp.spmatrix, rng: np.random.Generator):
    """Split the columns of A into two random halves sharing the same rows.

    Returns ``(A1, A2, info)``: the two halves restricted to photos present in
    both, with empty columns dropped, and a dict of sizes.
    """
    A = sp.csc_matrix(A)
    m = A.shape[1]
    in_first = np.zeros(m, dtype=bool)
    in_first[rng.permutation(m)[: m // 2]] = True
    A1, A2 = A[:, in_first], A[:, ~in_first]
    keep = (A1.getnnz(axis=1) > 0) & (A2.getnnz(axis=1) > 0)
    A1, A2 = A1[keep], A2[keep]
    A1 = A1[:, A1.getnnz(axis=0) > 0].tocsr()
    A2 = A2[:, A2.getnnz(axis=0) > 0].tocsr()
    info = {"photos_kept": int(keep.sum()), "photos_dropped": int((~keep).sum()),
            "collections_half1": A1.shape[1], "collections_half2": A2.shape[1]}
    return A1, A2, info


def best_matches(d1: Decomposition, d2: Decomposition, n_components: int):
    """For each of d1's first non-trivial components, the best |cosine| match in d2.

    Returns ``(component_indices, best_cos, matched_indices)`` with 0-based
    indices into d1 and d2.
    """
    idx1 = d1.nontrivial(n_components)
    idx2 = d2.nontrivial()
    U1 = d1.U[:, idx1] / np.linalg.norm(d1.U[:, idx1], axis=0)
    U2 = d2.U[:, idx2] / np.linalg.norm(d2.U[:, idx2], axis=0)
    sim = np.abs(U1.T @ U2)
    best = sim.argmax(axis=1)
    return idx1, sim[np.arange(len(idx1)), best], [idx2[b] for b in best]


def split_half_stability(
    A: sp.spmatrix, fit: FitFunction, k: int, seed: int = 0, n_splits: int = 3,
    n_components: int = 20,
) -> StabilityResult:
    """Average split-half stability of the first ``n_components`` non-trivial components."""
    best_by_split, match_by_split, splits = [], [], []
    comps = None
    for t in range(n_splits):
        rng = np.random.default_rng(seed + t)
        A1, A2, info = split_half(A, rng)
        d1, d2 = fit(A1, k, seed), fit(A2, k, seed)
        comps, best, match = best_matches(d1, d2, n_components)
        best_by_split.append(best)
        match_by_split.append(match)
        splits.append(info)
    best = np.array(best_by_split)  # (n_splits, n_components)
    table = pd.DataFrame({
        "component": [c + 1 for c in comps],
        "mean_best_cos": best.mean(axis=0),
        "min_best_cos": best.min(axis=0),
        "matches": [",".join(str(m[i] + 1) for m in match_by_split)
                    for i in range(len(comps))],
    })
    return StabilityResult(table, splits)
