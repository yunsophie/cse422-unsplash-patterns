"""Stage 3: the spectrum of a Decomposition, and per-component checks.

Pipeline role: used by scripts/analyze.py (scree.png, summary.txt,
comparison.txt); gallery.py uses share_of_total. Imports Decomposition from
src/decompose/base.py.

  share_of_total     each component's share of the total: variance explained
                     (pca) or share of ||M||_F^2 (svd)
  spectrum_table     one row per component: singular value, gap to the next
                     one, whether it is trivial, and share of total
  scree_plot         saves scree.png: singular value and share per component,
                     trivial components in grey (moved from the old scripts)
  svd_sanity_checks  for normalized SVD only: s[0] is 1 (within 1e-6), and
                     U[:, 0] is proportional to sqrt(photo counts)
                     (correlation above 0.999)
  fringe_counts      for each of the first non-trivial components, how many
                     photos have a large score, |U[i, j]| > 3 / sqrt(n_photos).
                     A small count means the component is driven by a small
                     fringe group rather than a broad theme.

Component numbers in every table are 1-based and count trivial components,
so for normalized SVD the first non-trivial component is component 2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.decompose.base import Decomposition


def share_of_total(decomp: Decomposition) -> tuple[np.ndarray | None, str]:
    """Each component's share of the total, and a label for it.

    PCA: variance explained. Normalized SVD: share of ||M||_F^2.
    Returns (None, "") if the decomposition has neither.
    """
    if "variance_explained" in decomp.extra:
        return np.asarray(decomp.extra["variance_explained"]), "variance explained"
    if "share" in decomp.extra:
        return np.asarray(decomp.extra["share"]), "share of ||M||_F^2"
    return None, ""


def spectrum_table(decomp: Decomposition) -> pd.DataFrame:
    """One row per component: singular value, gap to the next one, share of total.

    ``gap`` is s[j] - s[j+1] (empty for the last component).
    """
    s = decomp.s
    table = pd.DataFrame({
        "component": np.arange(1, decomp.k + 1),
        "singular_value": s,
        "gap_to_next": np.append(s[:-1] - s[1:], np.nan),
        "trivial": np.arange(decomp.k) < decomp.n_trivial,
    })
    share, label = share_of_total(decomp)
    if share is not None:
        table[label] = share
    return table


def scree_plot(decomp: Decomposition, path: str | Path) -> None:
    """Save a scree plot: singular values, and share of total if available.

    (Moved from src/svd_patterns.py and src/pca.py.)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    share, label = share_of_total(decomp)
    x = np.arange(1, decomp.k + 1)
    n_panels = 2 if share is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 3.5), squeeze=False)
    panels = [(decomp.s, "singular value")]
    if share is not None:
        panels.append((share, label))
    for ax, (y, ylabel) in zip(axes[0], panels):
        ax.plot(x, y, "o-", ms=3, color="#2a6fbb")
        if decomp.n_trivial:
            ax.plot(x[: decomp.n_trivial], y[: decomp.n_trivial], "o", ms=5,
                    color="#999999", label="trivial (skipped in analysis)")
            ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("component")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{decomp.method}: how much each component explains")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def svd_sanity_checks(
    decomp: Decomposition, photo_counts: np.ndarray, tol: float = 1e-6,
    min_corr: float = 0.999,
) -> dict:
    """Checks that hold for normalized SVD of a connected matrix.

    1. The top singular value is 1 (within ``tol``).
    2. U[:, 0] is proportional to sqrt(photo counts): Pearson correlation
       above ``min_corr``.

    Returns a dict with the measured values, a pass/fail for each, and
    ``passed`` (both pass).
    """
    top = float(decomp.s[0])
    corr = float(np.corrcoef(decomp.U[:, 0], np.sqrt(photo_counts))[0, 1])
    result = {
        "top_singular_value": top,
        "top_singular_value_ok": abs(top - 1.0) <= tol,
        "u0_sqrt_count_corr": corr,
        "u0_sqrt_count_corr_ok": corr > min_corr,
    }
    result["passed"] = result["top_singular_value_ok"] and result["u0_sqrt_count_corr_ok"]
    return result


def fringe_counts(
    decomp: Decomposition, n_components: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """How many photos have a large score on each of the first non-trivial components.

    A photo has a large score on component j if |U[i, j]| > multiplier /
    sqrt(n_photos); a unit vector spread evenly over all photos has every
    |entry| = 1 / sqrt(n_photos). A component where only a few photos have
    large scores is driven by a small fringe group rather than a broad theme.
    """
    threshold = multiplier / np.sqrt(decomp.n_photos)
    rows = []
    for j in decomp.nontrivial(n_components):
        n_large = int((np.abs(decomp.U[:, j]) > threshold).sum())
        rows.append({"component": j + 1, "n_large": n_large,
                     "frac_large": n_large / decomp.n_photos})
    table = pd.DataFrame(rows, columns=["component", "n_large", "frac_large"])
    table.attrs["threshold"] = threshold
    return table
