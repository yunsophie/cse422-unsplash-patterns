"""Projection scatter plots of photos on the leading components.

Run from the project root (reads existing results only; reruns nothing):

    conda run -n cse422 python scripts/figures/make_figures.py

Reads the processed folder (data/processed/) and results/decomposition/
{pca,svd,svd-reg}.npz. Writes to results/figures/ (200 dpi):

    projections_popularity.png  3 x 3 grid colored by log10(photo's collection
                                count). Rows: pca, svd, svd-reg. Columns: the
                                component pairs 1-2, 2-3, 1-3.
    projections_subject.png     the same grid, colored by subject
    projections_svd_tiny.png    svd: the pair that includes the component with
                                the smallest effective photo count among the
                                first 10 non-trivial ones, colored by subject,
                                with the 10 most extreme photos overall drawn
                                on top and labeled by their top collection title
    projections_era.png         svd-reg: the pair that includes the component
                                most correlated with upload date (|Spearman|,
                                first 10 non-trivial), colored by upload year
    flowers_saved_vs_downloaded.png
                                downloads vs. collection count for photos in the
                                collection-count range of the 500 most
                                flower-like svd-reg photos (highest scores on
                                non-trivial component 2), which are highlighted;
                                lines are per-bin medians

The last two also read the raw photos file (upload dates, sizes, downloads)
and come from the exploratory upload-era follow-up (scripts/exploratory/era_analysis.py).

Scores and axis numbering:
    pca      U * s, original numbering, popularity component included
             (PC1 is labeled "PC1 (popularity)")
    svd      degree-adjusted scores (src/analysis/scores.py), trivial component
    svd-reg  skipped, numbered by non-trivial component (1 = first non-trivial)

Labels (neither was used by the decompositions):
    popularity  log10 of the photo's collection count
    subject     each collection title (lowercased, runs of letters) matches a
                category if one of its words is a category word or a simple
                plural of one (+s, +es, y -> ies). A photo gets the category
                matched by the most of its collections; "mixed" if two or more
                categories tie for the most; "other" if none match.

Axis ranges (projection plots): the 1st-99th percentile of the plotted points
on each axis, plus a 5% margin; each panel notes how many points fall outside. In
projections_svd_tiny.png the range is widened to include the 10 highlighted
photos, which lie far beyond the 99th percentile.

Every plot shows the same random sample of photos (seed from config.py).
Prints the Spearman correlation between popularity and every axis of
projections_popularity.png, and the photo count per subject label.
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exploratory.era import photo_metadata  # noqa: E402
from src.analysis.scores import (  # noqa: E402
    degree_adjusted,
    degree_adjusted_collections,
    effective_sizes,
)
from src.config import add_config_args, config_from_args  # noqa: E402
from src.data import find_photo_files, read_photos  # noqa: E402
from src.decompose import load  # noqa: E402
from src.decompose.base import Decomposition  # noqa: E402
from src.matrix import load_processed  # noqa: E402

N_SAMPLE = 5000
POINT_SIZE = 3
ALPHA = 0.3
DPI = 200
PAIRS = [(1, 2), (2, 3), (1, 3)]  # axis numbers, 1-based
GRID_METHODS = ["pca", "svd", "svd-reg"]
TINY_METHOD = "svd"
TINY_SEARCH = 10  # look for the smallest effective photo count among these
N_LABELED = 10
PERCENTILES = (1, 99)
MARGIN = 0.05  # fraction of the percentile range added on each side
ERA_METHOD = "svd-reg"
ERA_SEARCH = 10  # look for the most upload-date-correlated among these
FLOWER_METHOD = "svd-reg"
FLOWER_COMPONENT = 2  # non-trivial; its positive end is flowers (see results/svd-reg/summary.txt)
FLOWER_N = 500
FLOWER_BINS = 10  # log-spaced collection-count bins for the median lines
MIN_PER_BIN = 10  # a bin's median is drawn only with at least this many photos
FLOWER_COLOR = "#009E73"  # same as "flowers and plants" in the subject plots
FLOWER_LINE = "#00664f"
OTHER_COLOR = "#bdbdbd"
OTHER_LINE = "#444444"

#: Subject categories and the title words that match them.
CATEGORIES = {
    "pets": ["dog", "puppy", "cat", "kitten", "kitty", "pet"],
    "wildlife": ["animal", "wildlife", "bird", "horse", "fauna", "zoo"],
    "flowers and plants": ["flower", "floral", "plant", "botanical", "garden", "rose"],
    "water": ["beach", "ocean", "sea", "water", "lake", "coast", "wave"],
    "landscape": ["mountain", "landscape", "forest", "hill", "valley", "nature"],
    "sky and space": ["sky", "cloud", "space", "star", "galaxy", "astronomy", "night"],
}
CATEGORY_NAMES = list(CATEGORIES)
#: Okabe-Ito colors (yellow and black left out: too faint / too heavy on white).
SUBJECT_COLORS = {
    "pets": "#E69F00",  # orange
    "wildlife": "#CC79A7",  # reddish purple
    "flowers and plants": "#009E73",  # bluish green
    "water": "#0072B2",  # blue
    "landscape": "#D55E00",  # vermillion
    "sky and space": "#56B4E9",  # sky blue
    "mixed": "#bdbdbd",
    "other": "#dddddd",
}
BACKGROUND_LABELS = ["other", "mixed"]  # drawn first, in light gray
LEGEND_ORDER = [*CATEGORY_NAMES, "mixed", "other"]

#: Sequential ramp for popularity: one hue, light -> dark.
POP_CMAP = LinearSegmentedColormap.from_list(
    "pop_blue", ["#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])

#: Second sequential ramp (upload year), a different hue from popularity: light -> dark.
ERA_CMAP = LinearSegmentedColormap.from_list(
    "era_orange", ["#fde0c5", "#f8b98b", "#f47230", "#c2501a", "#7a2e0c"])

ROW_TITLES = {"pca": "pca (U·s)", "svd": "svd (degree-adjusted)",
              "svd-reg": "svd-reg (degree-adjusted)"}

WORD = re.compile(r"[^\W\d_]+")  # runs of letters, any script


def set_style() -> None:
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "legend.title_fontsize": 14,
        "figure.titlesize": 18,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "text.color": "#191919",
        "axes.labelcolor": "#191919",
    })


# ---------------------------------------------------------------- scores

def grid_scores(decomp: Decomposition, A) -> tuple[np.ndarray, list[str]]:
    """The three plotted score columns and their axis names.

    pca: U * s, components 1-3 in the original numbering (PC1 is popularity).
    Others: degree-adjusted scores of non-trivial components 1-3.
    """
    if decomp.method == "pca":
        return (decomp.U * decomp.s)[:, :3], ["PC1 (popularity)", "PC2", "PC3"]
    S = degree_adjusted(decomp, A)[:, decomp.nontrivial(3)]
    return S, [f"component {i}" for i in (1, 2, 3)]


def nontrivial_scores(decomp: Decomposition, A) -> np.ndarray:
    """Degree-adjusted scores; column c is non-trivial component c + 1."""
    return degree_adjusted(decomp, A)[:, decomp.nontrivial()]


# ---------------------------------------------------------------- labels

def word_forms(word: str) -> set[str]:
    """A word and its simple plurals: +s, +es, and y -> ies."""
    forms = {word, word + "s", word + "es"}
    if word.endswith("y"):
        forms.add(word[:-1] + "ies")
    return forms


def subject_labels(A, titles) -> tuple[np.ndarray, np.ndarray]:
    """Each photo's subject label, and its per-category match counts (n_photos x 6)."""
    lookup = {form: c for c, (_, words) in enumerate(CATEGORIES.items())
              for w in words for form in word_forms(w)}
    rows, cols = [], []
    for j, title in enumerate(titles):
        matched = {lookup[w] for w in WORD.findall(str(title).lower()) if w in lookup}
        rows.extend([j] * len(matched))
        cols.extend(matched)
    T = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(titles), len(CATEGORIES)))
    counts = (sp.csr_matrix(A) @ T).toarray()  # collections matching each category
    best = counts.max(axis=1)
    n_best = (counts == best[:, None]).sum(axis=1)
    labels = np.array(CATEGORY_NAMES, dtype=object)[counts.argmax(axis=1)]
    labels[n_best > 1] = "mixed"
    labels[best == 0] = "other"
    return labels, counts


# ---------------------------------------------------------------- plotting

def subject_scatter(ax, x, y, subjects) -> None:
    """Draw "other" and "mixed" first in light gray, then the categories, largest first.

    Largest first keeps small categories from being buried under "landscape",
    which holds over a third of the photos.
    """
    sizes = Counter(subjects)
    for name in [*BACKGROUND_LABELS, *sorted(CATEGORY_NAMES, key=lambda c: -sizes[c])]:
        m = subjects == name
        ax.scatter(x[m], y[m], s=POINT_SIZE, alpha=ALPHA, color=SUBJECT_COLORS[name],
                   linewidths=0, rasterized=True)


def subject_legend(fig_or_ax, subjects, **kw):
    counts = Counter(subjects)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=9,
                      color=SUBJECT_COLORS[n], label=f"{n} ({counts[n]:,})")
               for n in LEGEND_ORDER]
    return fig_or_ax.legend(handles=handles, title="subject (photos in sample)",
                            frameon=False, **kw)


def percentile_range(v: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(v, PERCENTILES)
    pad = MARGIN * (hi - lo) if hi > lo else 1e-12
    return lo - pad, hi + pad


def note_outside(ax, x, y) -> int:
    """Write in the panel corner how many of the points (x, y) fall outside the axes."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    n = int(((x < x0) | (x > x1) | (y < y0) | (y > y1)).sum())
    ax.text(0.98, 0.98, f"{n:,} outside range", transform=ax.transAxes, ha="right",
            va="top", fontsize=14, color="#444444",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    return n


def set_percentile_limits(ax, x, y) -> None:
    ax.set_xlim(*percentile_range(x))
    ax.set_ylim(*percentile_range(y))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))  # small scores: long tick labels
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def grid_figure(grid, color_fn, title):
    """3 x 3 panels: one row per method in ``grid``, one column per pair in PAIRS."""
    fig, axes = plt.subplots(len(grid), len(PAIRS), figsize=(19, 18.5),
                             constrained_layout=True)
    for r, (method, (X, names)) in enumerate(grid.items()):
        for c, (a, b) in enumerate(PAIRS):
            ax = axes[r, c]
            x, y = X[:, a - 1], X[:, b - 1]
            color_fn(ax, x, y)
            set_percentile_limits(ax, x, y)
            note_outside(ax, x, y)
            ax.set_xlabel(names[a - 1])
            ax.set_ylabel(names[b - 1])
            ax.set_title(f"{ROW_TITLES[method]}: {a} vs {b}")
    fig.suptitle(title)
    return fig, axes


def label_extremes(ax, x, y, texts) -> None:
    """Label points with an evenly spaced column of text just to their right.

    The column spans the labeled points' own y-range, so it stays beside them;
    leader lines join each label to its point (highest label = highest point).
    """
    order = np.argsort(-y)
    x0, x1 = ax.get_xlim()
    text_x = x.max() + 0.06 * (x1 - x0)
    ys = np.linspace(y.max(), y.min(), len(order))
    for k, i in enumerate(order):
        ax.annotate(texts[i], xy=(x[i], y[i]), xytext=(text_x, ys[k]),
                    va="center", ha="left", fontsize=14, color="#191919",
                    arrowprops=dict(arrowstyle="-", color="#888888", linewidth=0.8,
                                    shrinkA=2, shrinkB=6))


def top_collection_title(A, photo: int, V: np.ndarray, sign: float, titles) -> str:
    """Title of the photo's collection that scores highest on the photo's side of the axis."""
    row = A.getrow(photo).indices
    best = row[np.argmax(sign * V[row])]
    return str(titles[best])


def era_figure(x, y, year, a: int, b: int, rho: float, path: Path) -> int:
    """svd-reg components a vs b colored by upload year; returns points outside the range."""
    fig, ax = plt.subplots(figsize=(12.5, 10), constrained_layout=True)
    lo, hi = np.nanpercentile(year, [1, 99])
    norm = Normalize(vmin=lo, vmax=hi)
    ax.scatter(x, y, c=year, cmap=ERA_CMAP, norm=norm, s=POINT_SIZE, alpha=ALPHA,
               linewidths=0, rasterized=True)
    set_percentile_limits(ax, x, y)
    n_out = note_outside(ax, x, y)
    ax.set_xlabel(f"component {a}")
    ax.set_ylabel(f"component {b}")
    ax.set_title(f"{ERA_METHOD} (degree-adjusted): {a} vs {b}, colored by upload year\n"
                 f"Component {b} is the most upload-date-correlated of the first {ERA_SEARCH} "
                 f"(Spearman {rho:+.2f}; exploratory)")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ERA_CMAP), ax=ax, extend="both",
                      shrink=0.8, pad=0.01)
    cb.set_label("upload year (colors span the 1st-99th percentile)")
    cb.ax.tick_params(labelsize=14)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return n_out


def flowers_figure(count: np.ndarray, downloads: np.ndarray, flower: np.ndarray,
                   path: Path) -> dict:
    """Downloads vs. collection count in the flower photos' count range, with per-bin medians.

    ``flower`` holds the indices of the highlighted photos. Returns the count
    range, group sizes, and the flower / other ratio of median downloads per
    bin and overall (geometric mean over bins, weighted by flower photos).
    """
    is_flower = np.zeros(len(count), bool)
    is_flower[flower] = True
    lo, hi = count[flower].min(), count[flower].max()
    in_range = (count >= lo) & (count <= hi)
    others = in_range & ~is_flower
    y = downloads + 1

    edges = np.geomspace(lo, hi + 1e-9, FLOWER_BINS + 1)
    bin_of = np.clip(np.digitize(count, edges) - 1, 0, FLOWER_BINS - 1)
    centers, med_f, med_o, ratios, weights = [], [], [], [], []
    for k in range(FLOWER_BINS):
        f = is_flower & (bin_of == k)
        o = others & (bin_of == k)
        if f.sum() >= MIN_PER_BIN and o.sum() >= MIN_PER_BIN:
            centers.append(np.sqrt(edges[k] * edges[k + 1]))
            med_f.append(np.median(y[f]))
            med_o.append(np.median(y[o]))
            ratios.append(med_f[-1] / med_o[-1])
            weights.append(f.sum())
    overall = float(np.exp(np.average(np.log(ratios), weights=weights))) if ratios else np.nan

    fig, ax = plt.subplots(figsize=(13, 9.5), constrained_layout=True)
    ax.scatter(count[others], y[others], s=POINT_SIZE, alpha=ALPHA, color=OTHER_COLOR,
               linewidths=0, rasterized=True, label=f"other photos ({others.sum():,})")
    ax.scatter(count[flower], y[flower], s=12, alpha=0.6, color=FLOWER_COLOR, linewidths=0,
               rasterized=True, label=f"{FLOWER_N} most flower-like photos")
    ax.plot(centers, med_o, color=OTHER_LINE, linewidth=2.5, marker="o", markersize=8,
            label="median, other photos")
    ax.plot(centers, med_f, color=FLOWER_LINE, linewidth=2.5, marker="o", markersize=8,
            label="median, flower-like photos")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("collections the photo is in")
    ax.set_ylabel("downloads (+1)")
    ax.set_title(f"{FLOWER_METHOD} component {FLOWER_COMPONENT} (flowers): downloads at equal "
                 f"collection count ({lo:.0f}-{hi:.0f} collections)\n"
                 f"Flower-like photos get {overall:.2f}x the median downloads of other photos "
                 "(per-bin ratio, averaged; exploratory)")
    ax.legend(loc="upper left", frameon=False, markerscale=1.5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return {"range": (lo, hi), "n_flower": int(len(flower)), "n_other": int(others.sum()),
            "bin_ratios": ratios, "overall_ratio": overall}


def short(text: str, width: int = 32) -> str:
    text = " ".join(text.split())
    return textwrap.shorten(text, width=width, placeholder="…") or text[:width]


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    cfg = config_from_args(parser.parse_args())
    out_dir = cfg.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    set_style()

    data = load_processed(cfg.processed_dir)
    A = data.matrix.A
    titles = data.matrix.collection_titles
    n = A.shape[0]

    decomps = {}
    for method in GRID_METHODS:
        d = load(cfg.decomposition_dir / f"{method}.npz")
        if d.U.shape[0] != n or d.Vt.shape[1] != A.shape[1]:
            sys.exit(f"{method}: decomposition shape does not match the processed matrix; "
                     "rerun scripts/02_decompose.py")
        decomps[method] = d

    counts = np.asarray(A.sum(axis=1)).ravel()
    popularity = np.log10(counts)
    subjects, _ = subject_labels(A, titles)

    rng = np.random.default_rng(cfg.seed)
    sample = np.sort(rng.choice(n, size=min(N_SAMPLE, n), replace=False))
    pop_s, subj_s = popularity[sample], subjects[sample]

    full_grid = {m: grid_scores(decomps[m], A) for m in GRID_METHODS}
    grid = {m: (X[sample], names) for m, (X, names) in full_grid.items()}

    # Figure 1: popularity
    norm = Normalize(vmin=pop_s.min(), vmax=pop_s.max())

    def pop_color(ax, x, y):
        ax.scatter(x, y, c=pop_s, cmap=POP_CMAP, norm=norm, s=POINT_SIZE, alpha=ALPHA,
                   linewidths=0, rasterized=True)

    fig, axes = grid_figure(grid, pop_color, "Photo projections colored by popularity "
                            f"({len(sample):,} sampled photos)")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=POP_CMAP), ax=axes,
                      shrink=0.5, pad=0.01)
    cb.set_label("log10(collections the photo is in)")
    cb.ax.tick_params(labelsize=14)
    path1 = out_dir / "projections_popularity.png"
    fig.savefig(path1, dpi=DPI)
    plt.close(fig)

    # Figure 2: subject
    fig, axes = grid_figure(grid, lambda ax, x, y: subject_scatter(ax, x, y, subj_s),
                            f"Photo projections colored by subject ({len(sample):,} sampled photos)")
    subject_legend(fig, subj_s, loc="outside right center")
    path2 = out_dir / "projections_subject.png"
    fig.savefig(path2, dpi=DPI)
    plt.close(fig)

    # Figure 3: svd's smallest component
    svd = decomps[TINY_METHOD]
    eff = effective_sizes(svd, A, TINY_SEARCH)
    eff["nontrivial"] = eff["component"] - svd.n_trivial
    tiny_row = eff.loc[eff["eff_photos"].idxmin()]
    tiny = int(tiny_row["nontrivial"])
    a, b = (1, tiny) if tiny != 1 else (1, 2)
    X_all = nontrivial_scores(svd, A)
    V = degree_adjusted_collections(svd, A)[:, svd.nontrivial()[tiny - 1]]
    on_tiny = X_all[:, tiny - 1]
    extreme = np.argsort(-np.abs(on_tiny))[:N_LABELED]  # photo indices, all photos
    labels = [short(top_collection_title(A, i, V, np.sign(on_tiny[i]), titles))
              for i in extreme]

    fig, ax = plt.subplots(figsize=(16, 10), constrained_layout=True)
    x, y = X_all[sample, a - 1], X_all[sample, b - 1]
    ex, ey = X_all[extreme, a - 1], X_all[extreme, b - 1]
    subject_scatter(ax, x, y, subj_s)
    ax.scatter(ex, ey, s=90, c=[SUBJECT_COLORS[s] for s in subjects[extreme]],
               edgecolors="#191919", linewidths=1.2, zorder=3)
    px, py = np.r_[x, ex], np.r_[y, ey]  # every plotted point
    (x0, x1), (y0, y1) = percentile_range(px), percentile_range(py)
    xpad, ypad = MARGIN * (ex.max() - ex.min() + 1e-12), MARGIN * (ey.max() - ey.min() + 1e-12)
    ax.set_xlim(min(x0, ex.min() - xpad), max(x1, ex.max() + xpad))
    ax.set_ylim(min(y0, ey.min() - ypad), max(y1, ey.max() + ypad))
    note_outside(ax, px, py)
    label_extremes(ax, ex, ey, labels)
    ax.set_xlabel(f"component {a}")
    ax.set_ylabel(f"component {b}")
    ax.set_title(f"svd (degree-adjusted): {a} vs {b}. Component {tiny} has the smallest "
                 f"effective photo count of the first {TINY_SEARCH} ({tiny_row['eff_photos']:.1f}).\n"
                 f"Large markers: its {N_LABELED} most extreme photos, labeled by top collection title")
    subject_legend(ax, subj_s, loc="lower right")
    path3 = out_dir / "projections_svd_tiny.png"
    fig.savefig(path3, dpi=DPI)
    plt.close(fig)

    # Figures 4-5 (exploratory upload-era follow-up): need the raw photo metadata.
    meta = photo_metadata(read_photos(find_photo_files(cfg.raw_dir)), data.matrix.photo_ids)
    year = meta["upload_year"].to_numpy(float)
    era_scores = nontrivial_scores(decomps[ERA_METHOD], A)[:, :ERA_SEARCH]
    ok = ~np.isnan(year)
    era_rhos = np.array([spearmanr(year[ok], era_scores[ok, c]).statistic
                         for c in range(era_scores.shape[1])])
    era_c = int(np.argmax(np.abs(era_rhos))) + 1
    ea, eb = (1, era_c) if era_c != 1 else (1, 2)
    path4 = out_dir / "projections_era.png"
    era_out = era_figure(era_scores[sample, ea - 1], era_scores[sample, eb - 1], year[sample],
                         ea, eb, era_rhos[era_c - 1], path4)

    flower_scores = nontrivial_scores(decomps[FLOWER_METHOD], A)[:, FLOWER_COMPONENT - 1]
    flower_idx = np.argsort(-flower_scores)[:FLOWER_N]
    Vf = degree_adjusted_collections(decomps[FLOWER_METHOD], A)[
        :, decomps[FLOWER_METHOD].nontrivial()[FLOWER_COMPONENT - 1]]
    flower_titles = [str(titles[j]) for j in np.argsort(-Vf)[:5]]
    path5 = out_dir / "flowers_saved_vs_downloaded.png"
    fl = flowers_figure(counts.astype(float), meta["downloads"].to_numpy(float), flower_idx, path5)

    # Report
    rows = []
    for method, (X, names) in full_grid.items():
        for k, name in enumerate(names):
            rows.append({
                "method": method,
                "axis": name,
                "spearman_sample": spearmanr(pop_s, X[sample, k]).statistic,
                "spearman_all": spearmanr(popularity, X[:, k]).statistic,
            })
    all_counts, s_counts = Counter(subjects), Counter(subj_s)
    print("Wrote:", path1, path2, path3, path4, path5, sep="\n  ")
    print(f"\nSample: {len(sample):,} of {n:,} photos (seed {cfg.seed})")
    print("\nSubject labels:")
    print(pd.DataFrame({"label": LEGEND_ORDER,
                        "all_photos": [all_counts[k] for k in LEGEND_ORDER],
                        "sample": [s_counts[k] for k in LEGEND_ORDER]}).to_string(index=False))
    print("\nSpearman(popularity, axis score), projections_popularity.png:")
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:+.3f}".format))
    print(f"\nsvd: smallest effective photo count among the first {TINY_SEARCH} non-trivial "
          f"components is component {tiny} ({tiny_row['eff_photos']:.1f}); plotted {a} vs {b}")
    print(f"Highlighted photos ({int(np.isin(extreme, sample).sum())} of {N_LABELED} also in the sample):")
    for i, lab in zip(extreme, labels):
        print(f"  {data.matrix.photo_ids[i]}  {on_tiny[i]:+.4f}  {subjects[i]:18s}  {lab}")
    print(f"\n{ERA_METHOD} Spearman(upload year, component), first {ERA_SEARCH} non-trivial: "
          + ", ".join(f"{c + 1}: {r:+.2f}" for c, r in enumerate(era_rhos)))
    print(f"projections_era.png: components {ea} vs {eb}; {era_out:,} points outside range")
    print(f"\n{FLOWER_METHOD} component {FLOWER_COMPONENT} top collection titles: "
          + "; ".join(flower_titles))
    print(f"flowers_saved_vs_downloaded.png: collection counts {fl['range'][0]:.0f}-"
          f"{fl['range'][1]:.0f}; {fl['n_flower']} flower-like vs {fl['n_other']:,} other photos; "
          f"per-bin median download ratios {[round(float(r), 2) for r in fl['bin_ratios']]}; "
          f"overall {fl['overall_ratio']:.2f}")


if __name__ == "__main__":
    main()
