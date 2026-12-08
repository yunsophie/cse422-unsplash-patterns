"""Stage 3: how much each component tracks photo popularity.

Pipeline role: used by scripts/03_analyze.py (summary.txt, comparison.txt).
Imports Decomposition from src/decompose/base.py.

  popularity_correlations  Spearman correlation between each photo's number of
                           collections and its |score| on each of the first
                           non-trivial components, for both the raw scores (U)
                           and the degree-adjusted scores (scores.py).

For the normalized methods, raw scores are scaled by sqrt(photo count), so
part of the raw correlation is built in. The degree-adjusted correlation is
the one to read as evidence of a popularity pattern.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.decompose.base import Decomposition


def popularity_correlations(
    decomp: Decomposition, photo_counts: np.ndarray, n_components: int = 5,
    adjusted: np.ndarray | None = None,
) -> pd.DataFrame:
    """Spearman(popularity, |score|) per component, raw and degree-adjusted.

    ``adjusted`` is the degree-adjusted score matrix (scores.degree_adjusted);
    if None, only the raw column is filled. Component numbers are 1-based.
    """
    photo_counts = np.asarray(photo_counts)
    rows = []
    for j in decomp.nontrivial(n_components):
        row = {"component": j + 1,
               "spearman_raw": float(spearmanr(photo_counts, np.abs(decomp.U[:, j])).statistic),
               "spearman_adjusted": np.nan}
        if adjusted is not None:
            row["spearman_adjusted"] = float(
                spearmanr(photo_counts, np.abs(adjusted[:, j])).statistic)
        rows.append(row)
    return pd.DataFrame(rows, columns=["component", "spearman_raw", "spearman_adjusted"])
