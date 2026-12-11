"""Exploratory figures: photos placed by their component scores.

Inspired by the PCA plots of genetic data (people colored by population), but
here each dot is a photo and the color is a broad visual theme taken from the
photo's AI keywords. Reads the processed matrix, the decompositions, and the
raw keywords / colors / photos tables; writes PNGs to results/viz/.

    conda run -n cse422 python scripts/visualize.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.features import load_colors, load_keywords, load_raw_photos  # noqa: E402
from src.analysis.scores import degree_adjusted, degree_adjusted_collections, row_normalized  # noqa: E402
from src.config import Config  # noqa: E402
from src.decompose.base import load  # noqa: E402
from src.matrix import load_processed  # noqa: E402

# Themes from AI-tagged keywords (made from the pixels, not from collections).
# Order = categorical palette slot order; "Other" is neutral gray.
THEMES = {
    "Coast & sea": {"sea", "ocean", "beach", "coast", "shoreline", "sea waves"},
    "Animals": {"animal", "mammal", "bird", "wildlife", "pet", "dog", "canine", "cat", "insect", "horse"},
    "Mountains & snow": {"mountain", "snow", "ice", "glacier", "peak", "mountain range"},
    "Food & drink": {"food", "drink", "meal", "dish", "coffee", "fruit", "dessert", "beverage"},
    "People": {"person", "human", "people", "clothing", "apparel", "face", "portrait"},
    "Flowers & plants": {"flower", "blossom", "petal", "flower arrangement", "geranium", "leaf", "houseplant"},
    "Space & night sky": {"astronomy", "outer space", "universe", "space", "night", "star", "galaxy", "milky way"},
    "City & architecture": {"building", "architecture", "city", "urban", "town", "housing", "tower", "skyscraper"},
}
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORS = dict(zip(THEMES, PALETTE)) | {"Other": "#c4c4c4"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#ececec"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def photo_themes(raw_dir, photo_ids) -> pd.Series:
    """One theme per photo: the theme with the most matching AI keywords."""
    ids = pd.Index(photo_ids)
    kw = load_keywords(raw_dir)
    kw = kw[kw.photo_id.isin(ids) & (kw.suggested_by_user != "t")]
    counts = pd.DataFrame(
        {t: kw[kw.keyword.isin(s)].groupby("photo_id").size() for t, s in THEMES.items()}
    ).reindex(ids).fillna(0)
    names = np.array(list(THEMES))
    best = names[counts.values.argmax(axis=1)]
    return pd.Series(np.where(counts.values.max(axis=1) > 0, best, "Other"), index=ids)


def zscores(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(0)) / S.std(0)


def scatter_by_theme(ax, x, y, labels, s=4, alpha=0.55):
    """Gray 'Other' underneath, then themes from largest to smallest so small ones stay visible."""
    order = ["Other"] + labels[labels != "Other"].value_counts().index.tolist()
    for t in order:
        m = (labels == t).values
        ax.scatter(x[m], y[m], s=s, c=COLORS[t], alpha=alpha if t != "Other" else 0.35,
                   linewidths=0, rasterized=True, label=t)


def clip_limits(ax, x, y, lo=0.2, hi=99.8, pad=0.05):
    for v, setter in ((x, ax.set_xlim), (y, ax.set_ylim)):
        a, b = np.percentile(v, [lo, hi])
        setter(a - pad * (b - a), b + pad * (b - a))


def theme_legend(fig, labels, **kw):
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=COLORS[t],
                          label=f"{t} ({(labels == t).sum():,})") for t in [*THEMES, "Other"]]
    fig.legend(handles=handles, frameon=False, labelcolor=TEXT, **kw)


# ---------------------------------------------------------------------------

def fig_structure(Z, labels, comp_names, out):
    """2x2 grid of component pairs, like the genetic-data figure."""
    pairs = [(2, 3), (3, 6), (6, 12), (7, 8)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
    for ax, (a, b), tag in zip(axes.flat, pairs, "ABCD"):
        x, y = Z[:, a - 2], Z[:, b - 2]
        scatter_by_theme(ax, x, y, labels)
        clip_limits(ax, x, y)
        ax.set_title(f"{tag}   component {a} vs {b}", loc="left")
        ax.set_xlabel(f"component {a}: {comp_names[a]}  (z-score)")
        ax.set_ylabel(f"component {b}: {comp_names[b]}  (z-score)")
    theme_legend(fig, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Photos in collection space (svd-reg, degree-adjusted scores), colored by AI-keyword theme",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_methods(decomps, A, labels, out):
    """First two non-trivial components of each method, same photos, same colors."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
    for ax, (m, d) in zip(axes.flat, decomps.items()):
        j = d.n_trivial
        S = zscores(degree_adjusted(d, A)[:, j:j + 2])
        scatter_by_theme(ax, S[:, 0], S[:, 1], labels)
        clip_limits(ax, S[:, 0], S[:, 1], lo=0.05, hi=99.95)
        ax.set_title(m, loc="left")
        ax.set_xlabel(f"component {j + 1} (z-score)")
        ax.set_ylabel(f"component {j + 2} (z-score)")
    theme_legend(fig, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Same photos, four decompositions: first two non-trivial components",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_tsne(Y, labels, rgb, out):
    """t-SNE map of 20 components: colored by theme, and by each photo's own dominant color."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.6))
    scatter_by_theme(a1, Y[:, 0], Y[:, 1], labels, s=3, alpha=0.7)
    a1.set_title("A   colored by AI-keyword theme", loc="left")
    a2.set_facecolor("#f4f4f4")
    a2.scatter(Y[:, 0], Y[:, 1], s=3, c=rgb, linewidths=0, rasterized=True)
    a2.set_title("B   each photo drawn in its own dominant color", loc="left")
    for ax in (a1, a2):
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    theme_legend(fig, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.3, -0.05))
    fig.suptitle("t-SNE of photos using 20 svd-reg components (row-normalized): who gets saved together",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_collections(decomp, A, titles, sizes, comps, out, n_label=7):
    """Collections (not photos) in the same two components, with the most extreme ones named."""
    C = degree_adjusted_collections(decomp, A)
    keep = sizes >= 20  # skip tiny collections; their scores are noisy
    x, y = zscores(C[keep, comps[0] - 1]), zscores(C[keep, comps[1] - 1])
    t = titles[keep]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(x, y, s=3, c="#9c9c9c", alpha=0.35, linewidths=0, rasterized=True)
    # Most extreme collections in three directions, listed as a text block beside each end.
    seen = set()
    for v, label, xy_text, ha in ((x, f"high on component {comps[0]}", (-10, -60), "right"),
                                  (y, f"high on component {comps[1]}", (40, -10), "left"),
                                  (-y, f"low on component {comps[1]}", (40, 10), "left")):
        names, anchor = [], None
        for i in np.argsort(-v):
            key = t[i].strip().lower()
            if key and key not in seen:
                seen.add(key)
                names.append(t[i].strip()[:30])
                anchor = i if anchor is None else anchor
                ax.scatter(x[i], y[i], s=14, c="#257de0", edgecolors="white", linewidths=1, zorder=3)
                if len(names) == n_label:
                    break
        ax.annotate(label + ":\n" + "\n".join(names), (x[anchor], y[anchor]), xytext=xy_text,
                    textcoords="offset points", ha=ha, va="top" if xy_text[1] < 0 else "bottom",
                    fontsize=8, color=TEXT, linespacing=1.3,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d0d0d0", lw=0.6),
                    arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
    ax.set_xlabel(f"component {comps[0]} (z-score)")
    ax.set_ylabel(f"component {comps[1]} (z-score)")
    ax.set_title(f"Collections with ≥ 20 photos in svd-reg components {comps[0]} and {comps[1]}; "
                 f"the most extreme are named", loc="left")
    fig.savefig(out)
    plt.close(fig)


def fig_popularity(decomps, A, out):
    """Hexbin of each method's first non-trivial component against how many collections a photo is in."""
    logdeg = np.log10(np.asarray(A.sum(axis=1)).ravel())
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True)
    for ax, (m, d) in zip(axes, decomps.items()):
        s = degree_adjusted(d, A)[:, d.n_trivial]
        s = s * np.sign(np.corrcoef(s, logdeg)[0, 1] or 1)
        r = np.corrcoef(s, logdeg)[0, 1]
        s = (s - s.mean()) / s.std()
        lo, hi = np.percentile(s, [0.2, 99.8])
        inside = (s >= lo) & (s <= hi)  # drop (not clip) the extreme 0.4% so they don't pile up on the edge
        ax.hexbin(logdeg[inside], s[inside], gridsize=40, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        ax.set_title(f"{m}   r = {r:+.2f}", loc="left")
        ax.set_xlabel("collections the photo is in (log10)")
        ax.grid(False)
    axes[0].set_ylabel("first non-trivial component (z-score)")
    fig.suptitle("Does the top theme just measure popularity? (shading = photo count, log scale)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def fig_map(photos, labels, out):
    """Geotagged photos on lon/lat axes, colored by theme."""
    lat = pd.to_numeric(photos["photo_location_latitude"], errors="coerce")
    lon = pd.to_numeric(photos["photo_location_longitude"], errors="coerce")
    ok = (lat.notna() & lon.notna() & ~((lat == 0) & (lon == 0))).values
    fig, ax = plt.subplots(figsize=(12, 6.2))
    scatter_by_theme(ax, lon.values[ok], lat.values[ok], labels[ok], s=5, alpha=0.7)
    ax.set_xlim(-180, 180), ax.set_ylim(-60, 80)
    ax.set_aspect("equal")
    ax.set_xlabel("longitude"), ax.set_ylabel("latitude")
    ax.set_title(f"Where the {ok.sum():,} geotagged photos were taken, colored by theme", loc="left")
    theme_legend(fig, labels[ok], loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main():
    cfg = Config()
    out_dir = cfg.results_dir / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    P = load_processed(cfg.processed_dir)
    A, ids = P.matrix.A, pd.Index(P.matrix.photo_ids)
    decomps = {m: load(cfg.decomposition_dir / f"{m}.npz") for m in ("svd", "svd-reg", "pca", "pca-normalized")}
    labels = photo_themes(cfg.raw_dir, ids)
    print(labels.value_counts().to_string())

    reg = decomps["svd-reg"]
    Z = zscores(degree_adjusted(reg, A)[:, 1:])  # column c = component c + 2
    names = {2: "animals", 3: "flowers & food", 6: "space & night", 7: "mountains",
             8: "coast vs mountains", 12: "people"}
    fig_structure(Z, labels, names, out_dir / "1_structure.png")
    fig_methods(decomps, A, labels, out_dir / "2_methods.png")

    colors = load_colors(cfg.raw_dir)
    colors["score"] = pd.to_numeric(colors["score"], errors="coerce")
    top = colors.sort_values("score").groupby("photo_id").tail(1).set_index("photo_id")
    rgb = (top.reindex(ids)[["red", "green", "blue"]].fillna(200).values / 255).clip(0, 1)
    X = row_normalized(degree_adjusted(reg, A), 20, reg.n_trivial)
    Y = TSNE(n_components=2, perplexity=40, init="pca", random_state=cfg.seed).fit_transform(X)
    fig_tsne(Y, labels, rgb, out_dir / "3_tsne.png")

    titles = pd.Series(P.matrix.collection_titles).fillna("").astype(str).values
    sizes = np.asarray(A.sum(axis=0)).ravel()
    fig_collections(reg, A, titles, sizes, (2, 3), out_dir / "4_collections.png")
    fig_popularity(decomps, A, out_dir / "5_popularity.png")

    raw = load_raw_photos(cfg.raw_dir).drop_duplicates("photo_id").set_index("photo_id").reindex(ids)
    fig_map(raw, labels, out_dir / "6_map.png")
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
