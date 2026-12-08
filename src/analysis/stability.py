"""Stage 3: split-half stability, i.e. do the components come back on independent data?

Pipeline role: used by scripts/03_analyze.py, which passes each method's fit
function, so the same code works for every method. Imports Decomposition
from src/decompose/base.py and degree_adjusted from scores.py.

Two checks, both on random halves of the collections (keeping only photos
present in both halves, so both halves have the same rows):

  split_half_stability  SINGLE-VECTOR stability: for each component of half
                        1, the best |cosine| match among half-2 components.
                        Underrates components with near-equal singular
                        values (see the caveat below).
  subspace_stability    SUBSPACE stability: for m = 2, 5, 10, 20, the
                        principal angles between the spans of the first m
                        non-trivial degree-adjusted photo scores of the two
                        halves (scipy.linalg.subspace_angles). Rotations
                        inside the span do not matter, so near-equal
                        components are judged fairly.
  subspace_cosines      cosines of the principal angles between two spans
  split_half            one random split of the collections into halves

The single-vector check was moved from src/svd_patterns.py and src/pca.py
and generalized to take the fit function as an argument. For each split:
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
from scipy.linalg import subspace_angles

from src.analysis.scores import degree_adjusted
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


def subspace_cosines(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Cosines of the principal angles between span(X) and span(Y), largest first.

    X and Y have the same number of rows; their columns need not be
    orthonormal. All cosines are 1 when the two spans are the same, whatever
    basis each is given in.
    """
    return np.sort(np.cos(subspace_angles(X, Y)))[::-1]


@dataclass
class SubspaceResult:
    """Subspace stability for each m, plus per-split values.

    ``table`` has one row per m: ``mean_cos`` (mean cosine of the principal
    angles, averaged over splits), ``mean_cos_sd`` (its standard deviation
    over splits), ``min_cos`` (smallest cosine, averaged over splits),
    ``min_cos_worst`` (smallest cosine in any split), ``n_splits``.
    """

    table: pd.DataFrame
    per_split: list[dict] = field(default_factory=list)


def subspace_stability(
    A: sp.spmatrix, fit: FitFunction, m_values=(2, 5, 10, 20), n_splits: int = 5,
    seed: int = 0,
) -> SubspaceResult:
    """Principal-angle stability of the first m non-trivial components, for each m.

    For each split (random generator seeded with seed + t): split the
    collections into halves keeping photos present in both, fit each half
    with k = max(m) + 1 components, take the first m non-trivial
    degree-adjusted photo scores of each half, and compare their spans. An m
    larger than the number of non-trivial components available is skipped.
    """
    m_values = sorted(set(int(m) for m in m_values))
    per_split = []
    for t in range(n_splits):
        A1, A2, info = split_half(A, np.random.default_rng(seed + t))
        k = min(max(m_values) + 1, min(*A1.shape, *A2.shape) - 1)
        d1, d2 = fit(A1, k, seed), fit(A2, k, seed)
        X, Y = degree_adjusted(d1, A1), degree_adjusted(d2, A2)
        for m in m_values:
            i1, i2 = d1.nontrivial(m), d2.nontrivial(m)
            if len(i1) < m or len(i2) < m:
                continue
            cos = subspace_cosines(X[:, i1], Y[:, i2])
            per_split.append({"split": t, "m": m, "mean_cos": float(cos.mean()),
                              "min_cos": float(cos.min()), **info})
    df = pd.DataFrame(per_split)
    if df.empty:
        table = pd.DataFrame(columns=["m", "mean_cos", "mean_cos_sd", "min_cos",
                                      "min_cos_worst", "n_splits"])
    else:
        g = df.groupby("m")
        table = pd.DataFrame({
            "mean_cos": g["mean_cos"].mean(),
            "mean_cos_sd": g["mean_cos"].std(ddof=1),
            "min_cos": g["min_cos"].mean(),
            "min_cos_worst": g["min_cos"].min(),
            "n_splits": g.size(),
        }).reset_index()
    return SubspaceResult(table, per_split)
