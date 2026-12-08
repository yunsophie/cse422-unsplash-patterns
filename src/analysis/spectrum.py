"""Stage 3: the spectrum of a Decomposition, sanity checks, titles, and plots.

Pipeline role: used by scripts/03_analyze.py (scree.png, null_comparison.png,
summary.txt, comparison.txt); gallery.py uses share_of_total. Imports
Decomposition from src/decompose/base.py.

  share_of_total       each component's share of the total: variance explained
                       (pca, pca-normalized) or share of ||M||_F^2 (svd, svd-reg)
  spectrum_table       one row per component: singular value, gap to the next
                       one, whether it is trivial, and share of total
  scree_plot           saves scree.png (moved from the old scripts)
  null_comparison_plot saves null_comparison.png: real non-trivial singular
                       values against the null maximum, by rank, per method
  svd_sanity_checks    for "svd" (pass/fail): s[0] is 1 within 1e-6, and
                       U[:, 0] is proportional to sqrt(photo counts)
  svd_reg_info         for "svd-reg" (information only, never fails): s[0],
                       and corr(U[:, 0], sqrt(photo count + tau_p))
  popularity_component_info
                       for "pca": why component 1 is treated as trivial
                       (its correlation with photo count, and its singular
                       value against the noise maximum at rank 1)
  top_titles           the collection titles with the largest positive and
                       negative scores on each of the first non-trivial
                       components, lowercased

Component numbers in every table are 1-based and count trivial components,
so for svd and svd-reg the first non-trivial component is component 2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.decompose.base import Decomposition


def share_of_total(decomp: Decomposition) -> tuple[np.ndarray | None, str]:
    """Each component's share of the total, and a label for it.

    PCA methods: variance explained. SVD methods: share of ||M||_F^2.
    Returns (None, "") if the decomposition has neither.
    """
    if "variance_explained" in decomp.extra:
        return np.asarray(decomp.extra["variance_explained"]), "variance explained"
    if "share" in decomp.extra:
        return np.asarray(decomp.extra["share"]), "share of ||M||_F^2"
    return None, ""


def spectrum_table(decomp: Decomposition) -> pd.DataFrame:
    """One row per component: singular value, gap to the next one, share of total.

    ``gap_to_next`` is s[j] - s[j+1] (empty for the last component). The share
    column is ``variance_explained`` (PCA methods) or ``frobenius_share``
    (sigma^2 / ||M||_F^2, SVD methods).
    """
    s = decomp.s
    table = pd.DataFrame({
        "component": np.arange(1, decomp.k + 1),
        "singular_value": s,
        "gap_to_next": np.append(s[:-1] - s[1:], np.nan),
        "trivial": np.arange(decomp.k) < decomp.n_trivial,
    })
    share, _ = share_of_total(decomp)
    if share is not None:  # column names without spaces, so the tables are easy to parse
        column = "variance_explained" if "variance_explained" in decomp.extra else "frobenius_share"
        table[column] = share
    return table


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def scree_plot(decomp: Decomposition, path: str | Path) -> None:
    """Save a scree plot: singular values, and share of total if available."""
    plt = _pyplot()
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


def null_comparison_plot(tables: dict[str, pd.DataFrame], path: str | Path) -> None:
    """Save null_comparison.png: one panel per method.

    ``tables`` maps method name to its null.parallel_analysis table. Each
    panel shows the real non-trivial singular values and the null maximum
    (and mean) by non-trivial rank; filled dots are above noise.
    """
    plt = _pyplot()
    n = len(tables)
    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.6 * rows), squeeze=False)
    for ax, (method, t) in zip(axes.ravel(), tables.items()):
        t = t[~t["trivial"]]
        rank = np.arange(1, len(t) + 1)
        above = t["above_noise"].to_numpy()
        ax.plot(rank, t["null_max"], "-", color="#c0392b", label="null maximum")
        ax.plot(rank, t["null_mean"], ":", color="#c0392b", alpha=0.6, label="null mean")
        ax.plot(rank, t["singular_value"], "-", color="#2a6fbb", alpha=0.5)
        ax.plot(rank[above], t["singular_value"].to_numpy()[above], "o", ms=4,
                color="#2a6fbb", label="real, above noise")
        ax.plot(rank[~above], t["singular_value"].to_numpy()[~above], "o", ms=4,
                mfc="white", color="#2a6fbb", label="real, not above noise")
        leading = int(np.argmin(above)) if not above.all() else len(above)
        ax.set_title(f"{method}: {int(above.sum())} of {len(t)} above noise, "
                     f"{leading} leading")
        ax.set_xlabel("non-trivial component rank")
        ax.set_ylabel("singular value")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def svd_sanity_checks(
    decomp: Decomposition, photo_counts: np.ndarray, tol: float = 1e-6,
    min_corr: float = 0.999,
) -> dict:
    """Checks that hold for normalized SVD ("svd") of a connected matrix.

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


def svd_reg_info(decomp: Decomposition, photo_counts: np.ndarray) -> dict:
    """For "svd-reg", information only: s[0] and corr(U[:, 0], sqrt(count + tau_p))."""
    tau = float(decomp.extra["tau_p"])
    return {
        "top_singular_value": float(decomp.s[0]),
        "u0_sqrt_count_tau_corr": float(
            np.corrcoef(decomp.U[:, 0], np.sqrt(np.asarray(photo_counts) + tau))[0, 1]),
        "tau_p": tau,
        "tau_c": float(decomp.extra["tau_c"]),
    }


def popularity_component_info(decomp: Decomposition, photo_counts: np.ndarray,
                              noise_table: pd.DataFrame | None = None) -> dict:
    """Component 1 as a popularity component: corr(U[:, 0], photo count), and
    (if a parallel-analysis table is given) its singular value against the
    noise maximum at rank 1."""
    info = {"corr_with_photo_count": float(
        np.corrcoef(decomp.U[:, 0], np.asarray(photo_counts, dtype=float))[0, 1]),
        "singular_value": float(decomp.s[0])}
    if noise_table is not None:
        null_max = float(noise_table.loc[noise_table["component"] == 1, "null_max"].iloc[0])
        info.update({"null_max": null_max, "below_noise_max": info["singular_value"] < null_max})
    return info


def top_titles(decomp: Decomposition, collection_titles, n_components: int = 10,
               n_titles: int = 5) -> pd.DataFrame:
    """Titles of the collections with the largest positive and negative scores.

    Uses the raw collection scores (Vt), as patterns.html does: degree-
    adjusted collection scores rank tiny collections (5-8 photos) highest,
    which is noisy. Titles are stripped and lowercased. One row per
    component, with columns ``component``, ``positive``, ``negative``
    (titles joined with "; ").
    """
    titles = np.array([str(t).strip().lower() for t in collection_titles], dtype=object)
    rows = []
    for j in decomp.nontrivial(n_components):
        v = decomp.Vt[j]
        rows.append({"component": j + 1,
                     "positive": "; ".join(titles[np.argsort(-v)[:n_titles]]),
                     "negative": "; ".join(titles[np.argsort(v)[:n_titles]])})
    return pd.DataFrame(rows, columns=["component", "positive", "negative"])
