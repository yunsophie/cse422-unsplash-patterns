"""Slide figure: which kind of information predicts four example components,
including when the photo was uploaded?

The same kind of chart as scripts/plot_feature_bars.py, with a fourth feature
set: the photo's upload year (one-hot, as in scripts/08_era.py). The image,
human-text and photographer R^2 come from results/features/r2_pca-normalized.csv
(written by scripts/04_features.py). The upload-year R^2 is computed here with
the feature tests' own cross_validated_r2 (same folds, alpha selection and
seed) and cached in results/features/r2_upload_year_pca-normalized.csv.

    conda run -n cse422 python scripts/plot_feature_bars_time.py

Writes results/features/r2_bars_time_dark.png (transparent background, for
dark slides) and results/features/r2_bars_time_light.png.

The upload-time result is exploratory (see results/era/summary.txt).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.analysis.era import upload_dates  # noqa: E402
from src.analysis.features import cross_validated_r2, one_hot  # noqa: E402
from src.analysis.scores import degree_adjusted  # noqa: E402
from src.data import find_photo_files, read_photos  # noqa: E402
from src.decompose.base import load  # noqa: E402
from src.matrix import load_processed  # noqa: E402

OUT = ROOT / "results" / "features"
YEAR_CSV = OUT / "r2_upload_year_pca-normalized.csv"
N_COMPONENTS = 15

# (component number in pca-normalized, label shown on the chart)
COMPONENTS = [(1, "Dogs\n(broad)"), (5, "Microbiology\n(niche)"),
              (6, "Protests &\nactivism (niche)"), (9, "Editorial\ntemplates (niche)")]
# (column, legend label)
FEATURES = [("clip", "Image (CLIP)"),
            ("user_text", "Human-written text"),
            ("photographer", "Photographer"),
            ("upload_year", "Upload year")]

# Categorical slots 1-4 of the reference palette, validated for each mode.
THEMES = {
    "dark": {"series": ["#338ced", "#e76624", "#00a888", "#d28e05"], "text": "#efefef",
             "muted": "#9c9c9c", "grid": "#3a3a4a", "surface": "none"},
    "light": {"series": ["#257de0", "#f47230", "#00b894", "#f2a600"], "text": "#191919",
              "muted": "#666666", "grid": "#e5e5e5", "surface": "#ffffff"},
}


def upload_year_r2(cfg: Config) -> pd.DataFrame:
    """Held-out R^2 of the upload year alone, for the first N_COMPONENTS components."""
    M = load_processed(cfg.processed_dir).matrix
    ids = list(M.photo_ids)
    d = load(cfg.decomposition_dir / "pca-normalized.npz")
    idx = d.nontrivial(N_COMPONENTS)
    Y = degree_adjusted(d, M.A)[:, idx]
    dates = upload_dates(read_photos(find_photo_files(cfg.raw_dir)), ids)
    years = one_hot(dates.dt.year.astype("Int64").astype(str).replace("<NA>", ""))
    r2 = cross_validated_r2(years, Y, cfg.feature_folds, cfg.seed)
    return pd.DataFrame({"component": [j + 1 for j in idx], "upload_year": r2})


def draw(table: pd.DataFrame, mode: str, path: Path) -> None:
    th = THEMES[mode]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    if th["surface"] == "none":
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
    else:
        fig.patch.set_facecolor(th["surface"])
        ax.set_facecolor(th["surface"])

    bar_h, gap = 0.18, 0.02  # bar thickness and the small gap between bars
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
                    fontsize=10.5, color=th["text"])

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
                    bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False, fontsize=10,
                    handlelength=1.0, handleheight=1.0)
    for t in leg.get_texts():
        t.set_color(th["text"])

    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=th["surface"] == "none")
    plt.close(fig)


def main() -> None:
    cfg = Config()
    if YEAR_CSV.exists():
        years = pd.read_csv(YEAR_CSV)
    else:
        years = upload_year_r2(cfg)
        years.to_csv(YEAR_CSV, index=False)
        print(f"wrote {YEAR_CSV}")
    table = pd.read_csv(OUT / "r2_pca-normalized.csv").merge(years, on="component")
    for mode in THEMES:
        path = OUT / f"r2_bars_time_{mode}.png"
        draw(table, mode, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
