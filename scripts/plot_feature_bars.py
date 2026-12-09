"""Slide figure: which kind of information predicts three example components?

Reads results/features/r2_pca-normalized.csv (written by scripts/04_features.py)
and draws a grouped bar chart of held-out R^2 for three pca-normalized
components -- a broad visual one (dogs) and two niche ones (cannabis /
smoking products, microbiology) -- and three feature sets: the CLIP image
embedding (what the image shows), human-written text, and the photographer.

    conda run -n cse422 python scripts/plot_feature_bars.py

Writes results/features/r2_bars_dark.png (transparent background, light text,
for dark slides) and results/features/r2_bars_light.png (for the report).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "features"

# (component number in pca-normalized, label shown on the chart)
COMPONENTS = [(1, "Dogs\n(broad)"), (3, "Cannabis / smoking\nproducts (niche)"),
              (5, "Microbiology\n(niche)")]
# (column in the csv, legend label)
FEATURES = [("clip", "Image (CLIP)"),
            ("user_text", "Human-written text"),
            ("photographer", "Photographer")]

# Categorical slots 1-3 of the reference palette, validated for each mode.
THEMES = {
    "dark": {"series": ["#338ced", "#e76624", "#00a888"], "text": "#efefef",
             "muted": "#9c9c9c", "grid": "#3a3a4a", "surface": "none"},
    "light": {"series": ["#257de0", "#f47230", "#00b894"], "text": "#191919",
              "muted": "#666666", "grid": "#e5e5e5", "surface": "#ffffff"},
}


def draw(table: pd.DataFrame, mode: str, path: Path) -> None:
    th = THEMES[mode]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    if th["surface"] == "none":
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
    else:
        fig.patch.set_facecolor(th["surface"])
        ax.set_facecolor(th["surface"])

    bar_h, gap = 0.22, 0.02  # bar thickness and the small gap between bars
    n = len(FEATURES)
    for g, (comp, _) in enumerate(COMPONENTS):
        row = table.loc[table["component"] == comp].iloc[0]
        for k, (col, _) in enumerate(FEATURES):
            value = max(float(row[col]), 0.0)
            y = g + (k - (n - 1) / 2) * (bar_h + gap)  # first feature on top, as in the legend
            ax.add_patch(FancyBboxPatch(
                (0, y - bar_h / 2), value, bar_h,
                boxstyle="round,pad=0,rounding_size=0.015",
                facecolor=th["series"][k], edgecolor="none", mutation_aspect=1))
            ax.text(value + 0.015, y, f"{row[col]:.2f}", va="center", ha="left",
                    fontsize=11, color=th["text"])

    ax.set_xlim(0, 1)
    ax.set_ylim(len(COMPONENTS) - 0.5, -0.5)
    ax.set_yticks(range(len(COMPONENTS)), [lab for _, lab in COMPONENTS],
                  fontsize=12, color=th["text"])
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="x", colors=th["muted"], labelsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Held-out R²  (1 = predicted perfectly, 0 = no better than the mean)",
                  color=th["muted"], fontsize=10)
    ax.grid(axis="x", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in th["series"]]
    leg = ax.legend(handles, [lab for _, lab in FEATURES], loc="lower center",
                    bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=10,
                    handlelength=1.0, handleheight=1.0)
    for t in leg.get_texts():
        t.set_color(th["text"])

    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=th["surface"] == "none")
    plt.close(fig)


def main() -> None:
    table = pd.read_csv(OUT / "r2_pca-normalized.csv")
    for mode in THEMES:
        path = OUT / f"r2_bars_{mode}.png"
        draw(table, mode, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
