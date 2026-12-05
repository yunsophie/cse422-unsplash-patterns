"""Stage 3: how much each component simply tracks photo popularity.

Pipeline role: used by scripts/analyze.py (summary.txt, comparison.txt).
Imports Decomposition from src/decompose/base.py.

  popularity_correlations  Spearman correlation between each photo's number of
                           collections and its |score| on each of the first
                           non-trivial components. Close to 1 means the
                           component mostly picks out popular photos rather
                           than a theme.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.decompose.base import Decomposition


def popularity_correlations(
    decomp: Decomposition, photo_counts: np.ndarray, n_components: int = 5
) -> pd.DataFrame:
    """Spearman correlation between popularity and |score| on each component.

    Popularity is the number of collections each photo is in (row sums of A).
    Uses the first ``n_components`` non-trivial components. A correlation near
    1 means the component mostly picks out popular photos rather than a theme.
    """
    photo_counts = np.asarray(photo_counts)
    rows = []
    for j in decomp.nontrivial(n_components):
        rho = spearmanr(photo_counts, np.abs(decomp.U[:, j])).statistic
        rows.append({"component": j + 1, "spearman_rho": float(rho)})
    return pd.DataFrame(rows, columns=["component", "spearman_rho"])
