"""EXPLORATORY follow-up: how much of the component and cluster structure is upload era?

Run from the project root (reads existing results only; reruns no
decomposition or clustering):

    conda run -n cse422 python scripts/exploratory/explore_metadata.py   # optional, first
    conda run -n cse422 python scripts/exploratory/era_analysis.py

Reads data/processed/, the raw photos file, results/decomposition/{svd-reg,svd}.npz,
the CLIP embeddings (data/embeddings/clip_vitb32.npy) and the svd-reg cluster
labels (results/clusters/svd-reg/photo_clusters.csv, from scripts/06_cluster.py).
Writes to results/era/:

    component_predictability.csv  per method and non-trivial component (first
                                  10): 5-fold cross-validated ridge R^2 from
                                  (a) CLIP, (b) upload year + portrait flag,
                                  (c) both, each with a shuffled-target control
    cluster_era.csv               per svd-reg cluster: median upload year, IQR,
                                  portrait share
    era_tests.json                Kruskal-Wallis test across clusters and the
                                  CLIP -> upload year regression
    summary.md                    the tables above, labeled exploratory

Photos without a CLIP embedding (3 NaN rows) are dropped from every
regression, so all feature sets use the same photos. See src/exploratory/era.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exploratory.era import (  # noqa: E402
    FOLDS,
    N_COMPONENTS,
    RIDGE_ALPHAS,
    cluster_era_table,
    component_predictability,
    kruskal_year,
    photo_metadata,
    predict_year,
)
from src.analysis.scores import degree_adjusted, effective_sizes  # noqa: E402
from src.config import add_config_args, config_from_args, write_json  # noqa: E402
from src.data import find_photo_files, read_photos  # noqa: E402
from src.decompose import load  # noqa: E402
from src.matrix import load_matrix  # noqa: E402
from src.utils import load_embeddings  # noqa: E402

METHODS = ["svd-reg", "svd"]
CLUSTER_METHOD = "svd-reg"
DEFAULT_EMBEDDINGS = ROOT / "data" / "embeddings" / "clip_vitb32.npy"
FEATURE_SETS = ["clip", "era", "both"]


def md_table(df: pd.DataFrame) -> str:
    """A pandas DataFrame as a GitHub markdown table (values already formatted)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def f3(x: float) -> str:
    return f"{x:.3f}"


def fmt_p(p: float) -> str:
    """A p-value, without printing an underflowed 0 as "0"."""
    return "< 1e-300" if p == 0 else f"= {p:.2g}"


def era_mark(row) -> str:
    """'**yes**' where era beats CLIP; noted when the gap is within one fold s.d."""
    if row["r2_era"] <= row["r2_clip"]:
        return ""
    gap = row["r2_era"] - row["r2_clip"]
    return "**yes**" + (" (within fold s.d.)" if gap < max(row["r2_era_sd"], row["r2_clip_sd"])
                        else "")


def year_error_note(res: dict) -> str:
    """One sentence comparing CLIP's median year error with the baseline's."""
    m, b = res["median_abs_error_years"], res["baseline_median_abs_error_years"]
    if m >= b:
        return (f"CLIP explains {100 * res['r2']:.0f}% of the variance in upload year, yet its "
                f"median error ({m:.2f} years) is {'worse than' if m > b else 'no better than'} "
                f"always guessing the median "
                f"year ({b:.2f} years). Ridge pulls predictions toward the mean year, so the "
                "R² comes mostly from the minority of very old or very recent photos; for a "
                "typical photo, CLIP does not date it better than the baseline.")
    return (f"CLIP's median error ({m:.2f} years) is {b - m:.2f} years smaller than always "
            f"guessing the median year ({b:.2f} years).")


def cluster_names(clusters_csv: Path, n_words: int = 4) -> dict[int, str]:
    """Cluster number -> its first few top title words (from scripts/06_cluster.py), if available."""
    if not clusters_csv.exists():
        return {}
    t = pd.read_csv(clusters_csv)
    return {int(r.cluster): ", ".join(str(r.top_words).split(", ")[:n_words])
            for r in t.itertuples()}


def exploration_section(path: Path) -> list[str]:
    """Headline upload-date correlations from scripts/exploratory/explore_metadata.py, if it was run."""
    if not path.exists():
        return ["(Run scripts/exploratory/explore_metadata.py to include the correlations that led here.)", ""]
    R = pd.read_csv(path)
    yr = R[R["feature"] == "submitted_year"]
    yr = yr.reindex(yr["rho"].abs().sort_values(ascending=False).index).head(5)
    t = pd.DataFrame({
        "method": yr["method"], "component": yr["component"],
        "Spearman(upload year, score)": yr["rho"].map("{:+.2f}".format),
        "partial, given collection count": yr["partial_rho_given_count"].map("{:+.2f}".format),
    })
    return [
        f"scripts/exploratory/explore_metadata.py examined {len(R)} correlations between component scores "
        "and photo metadata (3 methods x 10 components x 21 features). Upload year gave the "
        "largest ones. Details, including checks against prolific photographers and photo "
        "orientation, are in `explore_metadata.txt`.",
        "",
        md_table(t),
        "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS,
                        help=f"CLIP embeddings (default {DEFAULT_EMBEDDINGS})")
    args = parser.parse_args()
    cfg = config_from_args(args)
    out_dir = cfg.results_dir / "era"
    out_dir.mkdir(parents=True, exist_ok=True)

    M = load_matrix(cfg.processed_dir)
    A = M.A
    ids = list(M.photo_ids)
    meta = photo_metadata(read_photos(find_photo_files(cfg.raw_dir)), ids)
    year = meta["upload_year"].to_numpy(float)
    portrait = meta["portrait"].to_numpy(float)
    E, has_emb = load_embeddings(args.embeddings, ids)
    keep = has_emb & ~np.isnan(year) & ~np.isnan(portrait)
    print(f"{keep.sum():,} of {len(ids):,} photos have an embedding, upload date and size")

    # 2. Component scores from CLIP vs. upload era.
    era_X = np.column_stack([year, portrait])[keep]
    feature_sets = {"clip": E[keep], "era": era_X, "both": np.column_stack([E[keep], era_X])}
    tables = {}
    for method in METHODS:
        d = load(cfg.decomposition_dir / f"{method}.npz")
        S = degree_adjusted(d, A)[:, d.nontrivial(N_COMPONENTS)]
        print(f"{method}: ridge regressions for {S.shape[1]} components ...", flush=True)
        t = component_predictability(S[keep], feature_sets, FOLDS, cfg.seed)
        t.insert(1, "eff_photos", effective_sizes(d, A, N_COMPONENTS)["eff_photos"].to_numpy())
        t.insert(2, "spearman_upload_year",
                 [spearmanr(year[keep], S[keep, c]).statistic for c in range(S.shape[1])])
        t["era_beats_clip"] = t["r2_era"] > t["r2_clip"]
        t.insert(0, "method", method)
        tables[method] = t
    pred = pd.concat(tables.values(), ignore_index=True)
    pred.to_csv(out_dir / "component_predictability.csv", index=False)

    # 3. Upload era of the svd-reg clusters.
    clusters_dir = cfg.results_dir / "clusters" / CLUSTER_METHOD
    labels = pd.read_csv(clusters_dir / "photo_clusters.csv", dtype={"photo_id": str})
    labels = labels.set_index("photo_id")["cluster"].reindex(ids)
    if labels.isna().any():
        sys.exit(f"{clusters_dir / 'photo_clusters.csv'} does not cover every photo; "
                 "rerun scripts/06_cluster.py")
    clusters = labels.to_numpy(int)
    ctab = cluster_era_table(clusters, year, portrait)
    names = cluster_names(clusters_dir / "clusters.csv")
    ctab.insert(1, "top_words", ctab["cluster"].map(names).fillna(""))
    ctab.to_csv(out_dir / "cluster_era.csv", index=False)
    kw = kruskal_year(clusters, year)

    # 4. Can CLIP predict upload year?
    print("CLIP -> upload year ...", flush=True)
    yr_pred = predict_year(E[keep], year[keep], FOLDS, cfg.seed)

    write_json(out_dir / "era_tests.json", {
        "exploratory": True,
        "kruskal_wallis_upload_year_by_cluster": {"method": CLUSTER_METHOD, **kw},
        "clip_predicts_upload_year": yr_pred,
        "settings": {"folds": FOLDS, "seed": cfg.seed, "n_components": N_COMPONENTS,
                     "ridge_alphas": RIDGE_ALPHAS.tolist(),
                     "embeddings": str(args.embeddings)},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })

    # summary.md
    md = [
        "# Upload era: exploratory follow-up",
        "",
        "> **Exploratory analysis.** These tests were chosen after an open-ended scan of "
        "about 600 metadata correlations (`scripts/exploratory/explore_metadata.py`) had already shown "
        "the upload-date pattern. They were not planned in advance, and the p-value below "
        "is not corrected for that. Read them as a description of this dataset, not as a "
        "confirmed finding.",
        "",
        f"Photos: {keep.sum():,} of {len(ids):,} (photos without a CLIP embedding are dropped "
        f"from the regressions). Ridge regression, {FOLDS}-fold cross-validation (seed "
        f"{cfg.seed}); features are standardized and the ridge penalty is chosen inside each "
        "training fold. R² is the mean over held-out folds. The shuffled-target control fits "
        "the same model to a randomly permuted copy of the target; it should be about 0.",
        "",
        "## 1. Where this came from",
        "",
        *exploration_section(out_dir / "metadata_correlations.csv"),
        "## 2. Predicting component scores: image content vs. upload era",
        "",
        "Target: each photo's degree-adjusted score on a non-trivial component (numbered "
        "from 1). Features: (a) **CLIP**, the 512-dimensional image embedding; (b) **era**, "
        "upload year (with decimals) plus a portrait flag; (c) **both**. "
        "**era > CLIP** marks components where (b) beats (a); **both − CLIP** is what era "
        "adds on top of the image. Effective photos is the "
        "participation ratio of the scores (small = the component rests on a few photos).",
        "",
    ]
    for method, t in tables.items():
        shown = pd.DataFrame({
            "component": t["component"],
            "effective photos": t["eff_photos"].map("{:,.0f}".format),
            "Spearman(upload year)": t["spearman_upload_year"].map("{:+.2f}".format),
            "R² CLIP": t["r2_clip"].map(f3),
            "R² era": t["r2_era"].map(f3),
            "R² both": t["r2_both"].map(f3),
            "R² shuffled (CLIP / era / both)": [
                f"{a:+.3f} / {b:+.3f} / {c:+.3f}" for a, b, c in
                zip(t["r2_clip_shuffled"], t["r2_era_shuffled"], t["r2_both_shuffled"])],
            "both − CLIP": (t["r2_both"] - t["r2_clip"]).map("{:+.3f}".format),
            "era > CLIP": t.apply(era_mark, axis=1),
        })
        gain = t["r2_both"] - t["r2_clip"]
        big = t.loc[gain >= 0.05, "component"].tolist()
        md += [f"### {method}", "", md_table(shown), "",
               f"era beats CLIP on {int(t['era_beats_clip'].sum())} of {len(t)} components. "
               f"Adding era to CLIP raises R² by 0.05 or more on {len(big)} "
               f"(component{'s' if len(big) != 1 else ''} {', '.join(map(str, big)) or 'none'}), "
               "i.e. upload era carries information about those components that the image "
               "embedding does not.", ""]
    md += [
        "## 3. Upload era of the svd-reg clusters (K = 6)",
        "",
        "Cluster labels from `results/clusters/svd-reg/photo_clusters.csv`; top words "
        "from `clusters.csv`. All photos with an upload date are included.",
        "",
        md_table(pd.DataFrame({
            "cluster": ctab["cluster"],
            "top title words": ctab["top_words"],
            "photos": ctab["n_photos"].map("{:,}".format),
            "median upload year": ctab["median_year"].map("{:.1f}".format),
            "IQR (25th-75th)": [f"{a:.1f}-{b:.1f} ({c:.1f} y)" for a, b, c in
                                zip(ctab["q25_year"], ctab["q75_year"], ctab["iqr_years"])],
            "portrait share": ctab["portrait_share"].map("{:.2f}".format),
        })),
        "",
        f"Kruskal-Wallis test of upload year across the {kw['n_clusters']} clusters: "
        f"H = {kw['H']:,.1f}, p {fmt_p(kw['p'])} (n = {kw['n_photos']:,}). "
        f"Effect size ε² = {kw['epsilon_squared']:.3f}: cluster accounts for about "
        f"{100 * kw['epsilon_squared']:.1f}% of the variation in upload-year ranks. With this "
        "many photos the p-value is tiny for almost any difference; read ε².",
        "",
        "## 4. Can CLIP predict upload year?",
        "",
        md_table(pd.DataFrame({
            "photos": [f"{yr_pred['n_photos']:,}"],
            "R² (mean ± s.d. over folds)": [f"{yr_pred['r2']:.3f} ± {yr_pred['r2_sd']:.3f}"],
            "median absolute error": [f"{yr_pred['median_abs_error_years']:.2f} years"],
            "baseline error (predict the median year)":
                [f"{yr_pred['baseline_median_abs_error_years']:.2f} years"],
            "R² shuffled": [f"{yr_pred['r2_shuffled']:+.3f}"],
        })),
        "",
        year_error_note(yr_pred),
        "",
        "## Reading notes",
        "",
        "- **Era is two linear features against 512.** Upload year enters linearly, so a "
        "component that singles out one period (rather than a trend) is underrated by (b). "
        "CLIP has far more features, so (b) beating (a) is notable; (a) beating (b) is expected.",
        "- **Heavy tails.** Components with few effective photos have heavy-tailed scores, so "
        "their R² rests on a handful of photos and varies more from fold to fold (see the "
        "`_sd` columns in `component_predictability.csv`).",
        "- **Not causal.** Upload era and image content are themselves related (what people "
        "photograph and upload changes over time; section 4 measures how much), so neither "
        "R² isolates one cause.",
        "",
        "Files: `component_predictability.csv`, `cluster_era.csv`, `era_tests.json`, "
        "`metadata_correlations.csv`, `explore_metadata.txt`.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
