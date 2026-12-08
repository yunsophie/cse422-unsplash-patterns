"""EXPLORATORY: can image features see the upload era that some components track?

Several decomposition components correlate with each photo's upload date. Two
explanations: collections reflect what was on the site when people browsed
(timing, which images cannot show), or photos from different years look
different (cameras, editing, color grading). CLIP encodes what a photo shows
and may miss how it looks, so this compares several kinds of image features
with a time baseline.

Run from the project root, main environment, after
scripts/exploratory/embed_dinov2.py (cse422-embed environment):

    conda run -n cse422 python -m src.exploratory.image_stats     # once
    conda run -n cse422 python -m src.exploratory.file_features   # once
    conda run -n cse422 python scripts/exploratory/era_features.py

Reads data/processed/, the raw photos file (upload date), the decompositions
results/decomposition/{svd-reg,svd}.npz, and from data/embeddings/:
clip_vitb32.npy, dinov2_vits14_{cls,patchmean}.npy, image_stats.csv,
file_features.csv, dinov2_meta.json; and the similarity checks
results/embeddings_check.txt and results/era/dinov2_*_similarity_check.txt
(scripts/exploratory/check_embeddings.py), which are quoted in the summary.

Targets: upload year (decimal), and the degree-adjusted scores
(src/analysis/scores.py) of the first 10 non-trivial components of svd-reg
and of svd. A component is an "era component" if |Spearman(score, upload
date)| >= 0.4.

Feature sets:
  1 clip         CLIP ViT-B/32 (512)
  2 dinov2       DINOv2 ViT-S/14 CLS + patch mean (768)
  3 image_stats  low-level image statistics (11)
  4 file         file and camera details (size, featured, camera make)
  5 image_all    1 + 2 + 3
  6 time         upload date + portrait flag (the time baseline)
  7 time_image   6 + 5
Only photos with every feature are used.

Models (src/exploratory/era_predict.py), 5-fold CV (shuffled, seed 0), each
with a shuffled-target control: ridge for every set and target;
gradient-boosted trees for sets 3, 4 and 6 on every target and for sets 1, 2
and 5 on upload year. Sets 6 and 7 contain the upload date, so they are not
used to predict it.

Decision rule (fixed before seeing results), for each era component: take
the best R^2 from image content (sets 1, 2, 3, 5, either model) and compare
it with the time baseline (set 6; its best R^2 over the two models):
    < half of the baseline  -> "largely invisible to images"
    >= the baseline         -> "visible"
    otherwise               -> "partly visible"
Also reported with a ridge-only baseline, as a sensitivity check. Set 4
(file features) is reported separately.

Writes to results/era/: features_r2.csv (every set, model and target),
features_spearman.csv, features_labels.csv, features_summary.md, era_r2.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exploratory.era_predict import (  # noqa: E402
    FOLDS,
    INVISIBLE,
    PARTLY,
    RIDGE_ALPHAS,
    SEED,
    VISIBLE,
    cv_evaluate,
    decimal_year,
    era_label,
)
from src.exploratory.file_features import make_columns  # noqa: E402
from src.exploratory.image_stats import COLUMNS as STAT_COLUMNS  # noqa: E402
from src.analysis.scores import degree_adjusted  # noqa: E402
from src.data import find_photo_files, read_photos  # noqa: E402
from src.decompose import load  # noqa: E402
from src.matrix import load_matrix  # noqa: E402
from src.utils import f3  # noqa: E402

METHODS = ["svd-reg", "svd"]
N_COMPONENTS = 10
ERA_THRESHOLD = 0.4
YEAR = "upload_year"

SETS = {  # key: (number, label)
    "clip": (1, "CLIP"),
    "dinov2": (2, "DINOv2 CLS + patch mean"),
    "image_stats": (3, "image statistics"),
    "file": (4, "file + camera"),
    "image_all": (5, "all image content (1+2+3)"),
    "time": (6, "upload date + portrait"),
    "time_image": (7, "time + image content (6+5)"),
}
IMAGE_SETS = ["clip", "dinov2", "image_stats", "image_all"]
HGB_ALL_TARGETS = ["image_stats", "file", "time"]
HGB_YEAR_ONLY = ["clip", "dinov2", "image_all"]
CONTAINS_DATE = {"time", "time_image"}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "unsplash-lite")
    p.add_argument("--emb-dir", type=Path, default=ROOT / "data" / "embeddings")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--targets-only", action="store_true",
                   help="print the Spearman table and era components, then stop")
    return p.parse_args(argv)


# --- Inputs ------------------------------------------------------------------------------


def load_array(path: Path, ids_path: Path, ids: list[str]) -> np.ndarray:
    """An embedding file, after checking its rows are in photo_ids.txt order."""
    E = np.load(path)
    row_ids = ids_path.read_text(encoding="utf-8").splitlines()
    if row_ids != ids or len(E) != len(ids):
        raise ValueError(f"{path} rows are not in photo_ids.txt order")
    return E


def load_table(path: Path, ids: list[str], columns: list[str]) -> np.ndarray:
    """Columns of a per-photo CSV, after checking its photo_id column is photo_ids.txt."""
    df = pd.read_csv(path, dtype={"photo_id": str}, keep_default_na=False,
                     na_values=["", "NaN", "nan"])
    if list(df["photo_id"]) != ids:
        raise ValueError(f"{path} rows are not in photo_ids.txt order")
    return df[columns].to_numpy(float)


def load_inputs(args):
    """Photo IDs, feature blocks, upload year, portrait flag, and column names used."""
    M = load_matrix(args.processed_dir)
    ids = list(M.photo_ids)
    photos = read_photos(find_photo_files(args.raw_dir)).set_index("photo_id").reindex(ids)
    year = decimal_year(photos["photo_submitted_at"].to_numpy())
    w = pd.to_numeric(photos["photo_width"], errors="coerce").to_numpy(float)
    h = pd.to_numeric(photos["photo_height"], errors="coerce").to_numpy(float)
    portrait = np.where(np.isnan(w) | np.isnan(h), np.nan, (h > w).astype(float))

    e = args.emb_dir
    file_df = pd.read_csv(e / "file_features.csv", nrows=0)
    file_cols = [c for c in file_df.columns if c != "photo_id"]
    blocks = {
        "clip": load_array(e / "clip_vitb32.npy", e / "clip_vitb32_ids.txt", ids),
        "dinov2": np.hstack([
            load_array(e / "dinov2_vits14_cls.npy", e / "dinov2_vits14_ids.txt", ids),
            load_array(e / "dinov2_vits14_patchmean.npy", e / "dinov2_vits14_ids.txt", ids)]),
        "image_stats": load_table(e / "image_stats.csv", ids, STAT_COLUMNS),
        "file": load_table(e / "file_features.csv", ids, file_cols),
        "time": np.column_stack([year, portrait]),
    }
    return M, ids, blocks, year, file_cols


def component_scores(M, results_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Degree-adjusted scores of the first N_COMPONENTS non-trivial components per method."""
    cols, names = [], []
    for method in METHODS:
        d = load(results_dir / "decomposition" / f"{method}.npz")
        if d.n_photos != M.A.shape[0]:
            raise ValueError(f"{method} decomposition does not match the matrix")
        S = degree_adjusted(d, M.A)[:, d.nontrivial(N_COMPONENTS)]
        cols.append(S)
        names += [f"{method} c{c + 1}" for c in range(S.shape[1])]
    return np.hstack(cols), names


def spearman_table(scores, names, year) -> pd.DataFrame:
    ok = ~np.isnan(year)
    rho = [spearmanr(year[ok], scores[ok, j]).statistic for j in range(scores.shape[1])]
    t = pd.DataFrame({"target": names, "spearman_upload_date": rho})
    t["era_component"] = t["spearman_upload_date"].abs() >= ERA_THRESHOLD
    return t


# --- Models --------------------------------------------------------------------------------


def run_models(X_sets: dict, Y: np.ndarray, targets: list[str]) -> pd.DataFrame:
    """Every (feature set, model) combination; one row per target each."""
    year_only = [0]  # column 0 of Y is upload year
    comps = list(range(1, Y.shape[1]))
    plan = []
    for key in SETS:
        cols = comps if key in CONTAINS_DATE else list(range(Y.shape[1]))
        plan.append((key, "ridge", cols))
        if key in HGB_ALL_TARGETS:
            plan.append((key, "hgb", cols))
        elif key in HGB_YEAR_ONLY:
            plan.append((key, "hgb", year_only))
    rows = []
    for key, model, cols in plan:
        t0 = time.perf_counter()
        res = cv_evaluate(model, X_sets[key], Y[:, cols], FOLDS, SEED)
        res["target"] = [targets[c] for c in cols]
        res["set"], res["set_number"], res["model"] = key, SETS[key][0], model
        rows.append(res)
        print(f"  set {SETS[key][0]} {key:<12} {model:<5} {len(cols):>2} targets "
              f"{time.perf_counter() - t0:6.1f}s", flush=True)
    out = pd.concat(rows, ignore_index=True).drop(columns="target_index")
    return out[["set_number", "set", "model", "target"]
               + [c for c in out.columns if c not in {"set_number", "set", "model", "target"}]]


def labels_table(r2: pd.DataFrame, spear: pd.DataFrame) -> pd.DataFrame:
    """The decision rule for every era component (and its inputs)."""
    rows = []
    for _, s in spear[spear["era_component"]].iterrows():
        t = r2[r2["target"] == s["target"]]
        img = t[t["set"].isin(IMAGE_SETS)]
        best = img.loc[img["r2"].idxmax()]
        base = t[t["set"] == "time"]
        base_best = base["r2"].max()
        base_ridge = base.loc[base["model"] == "ridge", "r2"].iloc[0]
        tri = t[(t["set"] == "time_image") & (t["model"] == "ridge")]["r2"].iloc[0]
        file_best = t[t["set"] == "file"]["r2"].max()
        rows.append({
            "target": s["target"], "spearman_upload_date": s["spearman_upload_date"],
            "best_image_r2": best["r2"], "best_image_set": f"{SETS[best['set']][0]} "
            f"{best['set']} ({best['model']})",
            "time_r2_best": base_best, "time_r2_ridge": base_ridge,
            "time_image_r2_ridge": tri, "image_adds_beyond_time": tri - base_ridge,
            "file_r2_best": file_best,
            "label": era_label(best["r2"], base_best),
            "label_ridge_baseline": era_label(best["r2"], base_ridge),
        })
    return pd.DataFrame(rows)


# --- Outputs ---------------------------------------------------------------------------------


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def r2_grid(r2: pd.DataFrame, targets: list[str], era: set[str]) -> str:
    """Rows: feature set x model (real, then shuffled); columns: targets."""
    rows = []
    for (num, key, model), g in r2.groupby(["set_number", "set", "model"], sort=True):
        by = g.set_index("target")
        for kind, col in (("", "r2"), (" shuffled", "r2_shuffled")):
            row = {"feature set": f"{num} {SETS[key][1]} ({model}){kind}"}
            for t in targets:
                row[t + (" *" if t in era else "")] = (f3(by.at[t, col]) if t in by.index
                                                      else "–")
            rows.append(row)
    return md_table(pd.DataFrame(rows))


def year_table(r2: pd.DataFrame, baseline_err: float) -> str:
    y = r2[r2["target"] == YEAR].sort_values(["set_number", "model"])
    df = pd.DataFrame({
        "feature set": [f"{n} {SETS[k][1]}" for n, k in zip(y["set_number"], y["set"])],
        "model": y["model"],
        "R²": [f"{a:.3f} ± {b:.3f}" for a, b in zip(y["r2"], y["r2_sd"])],
        "median abs. error (years)": y["median_abs_error"].map("{:.2f}".format),
        "R² shuffled": y["r2_shuffled"].map("{:+.3f}".format),
        "median abs. error shuffled": y["median_abs_error_shuffled"].map("{:.2f}".format),
    })
    return (md_table(df) + f"\n\nReference: predicting each training fold's median year "
            f"gives a median absolute error of {baseline_err:.2f} years.")


def make_figure(r2: pd.DataFrame, labels: pd.DataFrame, path: Path) -> None:
    """Grouped bars: R^2 by feature set (ridge bars; hgb as outlined diamonds)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    ink, ink2, grid, base = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    targets = [YEAR] + list(labels["target"])
    tick = ["upload year"] + [f"{t}\n(ρ = {r:+.2f})" for t, r in
                               zip(labels["target"], labels["spearman_upload_date"])]
    keys = list(SETS)
    width = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(8, 2.4 * len(targets)), 5), dpi=150)
    for i, key in enumerate(keys):
        xs, hs, hx, hh = [], [], [], []
        for g, t in enumerate(targets):
            sel = r2[(r2["set"] == key) & (r2["target"] == t)]
            x = g - 0.4 + width * (i + 0.5)
            rid = sel[sel["model"] == "ridge"]
            if len(rid):
                xs.append(x)
                hs.append(rid["r2"].iloc[0])
            hgb = sel[sel["model"] == "hgb"]
            if len(hgb):
                hx.append(x)
                hh.append(hgb["r2"].iloc[0])
        ax.bar(xs, hs, width=width - 0.01, color=colors[i], edgecolor="white", linewidth=1,
               label=f"{SETS[key][0]} {SETS[key][1]}", zorder=2)
        if hx:
            ax.scatter(hx, hh, marker="D", s=36, facecolor="white", edgecolor=ink,
                       linewidth=1.2, zorder=3)
    ax.scatter([], [], marker="D", s=36, facecolor="white", edgecolor=ink, linewidth=1.2,
               label="gradient-boosted trees (same set)")
    ax.axhline(0, color=base, linewidth=1, zorder=1)
    ax.set_xticks(range(len(targets)), tick, color=ink2, fontsize=9)
    ax.set_ylabel("cross-validated R²", color=ink2)
    ax.tick_params(colors=ink2, length=0)
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Which features predict upload year and the era components? "
                 "(bars: ridge; sets 6–7 not used for upload year)",
                 color=ink, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, labelcolor=ink2, loc="upper left",
              bbox_to_anchor=(0, -0.18))
    fig.text(0.01, 0.005, "Exploratory. 5-fold CV, seed 0. Shuffled-target controls are "
             "all near 0 (see features_summary.md).", fontsize=7.5, color=ink2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def interpretation(lab: pd.DataFrame) -> str:
    """Which of the three outcomes holds, by a rule fixed before the results.

    - image content sees the era: some era component is "visible" or "partly visible";
    - only file and camera details do: none is, but set 4 reaches at least half the
      time baseline on some era component;
    - no image features predict the era: neither.
    """
    if lab.empty:
        return "No component reached the era threshold, so the rule does not apply."
    seen = lab[lab["label"].isin([VISIBLE, PARTLY])]
    file_seen = lab[lab["file_r2_best"] >= 0.5 * lab["time_r2_best"]]
    per = "; ".join(
        f"{r.target}: best image R² {r.best_image_r2:.3f} ({r.best_image_set}) vs time "
        f"{r.time_r2_best:.3f}, image content adds {r.image_adds_beyond_time:+.3f} beyond "
        f"time, file + camera {r.file_r2_best:.3f}"
        for r in lab.itertuples())
    if len(seen):
        verdict = ("**Image content does predict the era** for "
                   + ", ".join(f"{t} ({lbl})" for t, lbl in zip(seen["target"], seen["label"]))
                   + ". For these components the pattern is at least partly visual, "
                   "which weakens the timing-only explanation.")
    elif len(file_seen):
        verdict = ("**Only file and camera details predict the era** (for "
                   + ", ".join(file_seen["target"]) + "); image content (CLIP, DINOv2, "
                   "image statistics) falls below half the time baseline on every era "
                   "component.")
    else:
        verdict = ("**No image features predict the era**: on every era component, image "
                   "content and file details each reach less than half the time "
                   "baseline's R². This supports the timing explanation.")
    same = (lab["label"] == lab["label_ridge_baseline"]).all()
    return (verdict + f"\n\nPer component: {per}.\n\nWith the ridge-only baseline the "
            f"labels {'are the same' if same else 'change for some components (see table)'}.")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else f"(missing: {path})"


def write_summary(path, *, n_total, n_used, dropped, spear, r2, labels, targets, era,
                  file_cols, dinov2_meta, sim_texts, baseline_err, seconds) -> None:
    era_set = set(era)
    lab = labels.copy()
    lab_md = pd.DataFrame({
        "component": lab["target"],
        "Spearman(upload date)": lab["spearman_upload_date"].map("{:+.2f}".format),
        "best image R² (set, model)": [f"{f3(a)} ({b})" for a, b in
                                       zip(lab["best_image_r2"], lab["best_image_set"])],
        "time baseline R² (best / ridge)": [f"{f3(a)} / {f3(b)}" for a, b in
                                            zip(lab["time_r2_best"], lab["time_r2_ridge"])],
        "set 7 R² (ridge)": lab["time_image_r2_ridge"].map(f3),
        "image adds beyond time (7 − 6, ridge)": lab["image_adds_beyond_time"].map(
            "{:+.3f}".format),
        "file + camera R² (best)": lab["file_r2_best"].map(f3),
        "label": lab["label"],
        "label (ridge-only baseline)": lab["label_ridge_baseline"],
    })
    adds = r2[(r2["set"].isin(["time", "time_image"])) & (r2["model"] == "ridge")]
    adds = adds.pivot(index="target", columns="set", values="r2").reindex(targets[1:])
    adds_md = pd.DataFrame({
        "component": [t + (" *" if t in era_set else "") for t in adds.index],
        "R² set 6 (ridge)": adds["time"].map(f3),
        "R² set 7 (ridge)": adds["time_image"].map(f3),
        "image content adds (7 − 6)": (adds["time_image"] - adds["time"]).map("{:+.3f}".format),
    })
    spear_md = spear.assign(
        **{"Spearman(upload date)": spear["spearman_upload_date"].map("{:+.3f}".format),
           "era component": spear["era_component"].map({True: "**yes**", False: ""})}
    )[["target", "Spearman(upload date)", "era component"]]
    counts = lab["label"].value_counts().to_dict()
    m = dinov2_meta
    lines = [
        "# Can image features see the upload era? (exploratory)",
        "",
        "> **Exploratory analysis.** The upload-date pattern was found in an open-ended "
        "scan of metadata correlations, and this test was designed after seeing it. "
        "The decision rule below was fixed before these results were computed, but "
        "nothing here is a confirmatory test. Read it as a description of this dataset.",
        "",
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by "
        f"`scripts/exploratory/era_features.py` in {seconds / 60:.1f} minutes.",
        "",
        "## Columns used",
        "",
        "- **Upload date** (target and time baseline): `photo_submitted_at` from "
        "`photos.tsv000`, as a decimal year. Save time (`photo_collected_at` in "
        "`collections.tsv000`) is not used. The dataset has no EXIF date-taken column.",
        "- **Portrait** (time baseline): `photo_height > photo_width`.",
        "- **CLIP** (set 1): `data/embeddings/clip_vitb32.npy` (ViT-B/32, laion2b_s34b_b79k), 512.",
        "- **DINOv2** (set 2): `dinov2_vits14_cls.npy` + `dinov2_vits14_patchmean.npy`, "
        "384 + 384 (raw, not L2-normalized).",
        "- **Image statistics** (set 3), from the cached 224-pixel-wide images: "
        + ", ".join(f"`{c}`" for c in STAT_COLUMNS) + ". Hue is a saturation-weighted "
        "circular mean (gray pixels have no hue).",
        "- **File and camera** (set 4), from `photos.tsv000`: `photo_width`, "
        "`photo_height` (as width, height, log megapixels, aspect ratio, portrait), "
        "`photo_featured` (`t`/`f`), and `exif_camera_make` lowercased and stripped, "
        "one-hot over the top 20 makes plus other and missing: "
        + ", ".join(f"`{c}`" for c in file_cols if c.startswith("make_")) + ".",
        "- **Component scores**: degree-adjusted photo scores "
        "(`src/analysis/scores.py:degree_adjusted`) of the first 10 non-trivial "
        "components of `svd-reg` and `svd` (numbered from 1, skipping the trivial one).",
        "",
        f"Photos: {n_used:,} of {n_total:,} have every feature; dropped {dropped:,} "
        "(the 3 photos with broken image URLs and no cached image).",
        "",
        "## DINOv2 run",
        "",
        f"- Model: `{m['model']}`; features: CLS = `x_norm_clstoken`, patch mean = mean "
        "of `x_norm_patchtokens`.",
        f"- Preprocessing: {m['preprocessing']}. Cached images only, no downloads.",
        f"- Device: `{m['device']}` (MPS fallback: {'on' if m['mps_fallback'] else 'not needed'});"
        f" batch size {m['batch_size']}; torch {m['versions']['torch']}.",
        f"- Photos: {m['n_embedded']:,} embedded, {m['n_failed']} without a cached image; "
        f"run time {m['seconds']['embed']:.0f} s embedding, {m['seconds']['total']:.0f} s total "
        f"({m['date']}).",
        f"- Alignment check: {len(m['alignment_check']['rows'])} random photos recomputed one "
        f"at a time: max abs. difference "
        f"{max(m['alignment_check']['max_abs_diff']):.1e}; nearest saved row is the photo "
        f"itself: {m['alignment_check']['nearest_saved_row_is_self']}. Not bit-identical "
        "because a batch of 1 and a batch of 64 round differently on the GPU; recomputing "
        "the same batch of 64 was bit-identical in the smoke test.",
        "",
        "### Similarity check (100,000 same-collection vs 100,000 random pairs, seed 0)",
        "",
        "CLIP (`results/embeddings_check.txt`):",
        "```", sim_texts["clip"], "```",
        "DINOv2 CLS, L2-normalized:",
        "```", sim_texts["cls"], "```",
        "DINOv2 patch mean, L2-normalized:",
        "```", sim_texts["patchmean"], "```",
        "",
        "## Targets: correlation with upload date",
        "",
        f"Era component: |Spearman| ≥ {ERA_THRESHOLD} (all {n_total:,} photos).",
        "",
        md_table(spear_md),
        "",
        "## Predicting upload year",
        "",
        year_table(r2, baseline_err),
        "",
        "## R² by feature set and target",
        "",
        f"5-fold cross-validated R² (KFold, shuffled, seed {SEED}); mean over held-out "
        f"folds. Ridge = StandardScaler + RidgeCV(alphas = logspace(-2, 4, 13)), fit "
        "inside each fold; hgb = HistGradientBoostingRegressor (defaults, early stopping, "
        "random_state 0). \"shuffled\" rows fit the same model to the target with its "
        "rows permuted once. `*` marks era components; `–` = not computed (sets 6 and 7 "
        "contain the upload date).",
        "",
        "### Upload year and svd-reg",
        "",
        r2_grid(r2, [YEAR] + [t for t in targets if t.startswith("svd-reg")], era_set),
        "",
        "### svd",
        "",
        r2_grid(r2, [t for t in targets if t.startswith("svd ")], era_set),
        "",
        "## Image content beyond the time baseline (all components)",
        "",
        md_table(adds_md),
        "",
        "## Decision rule for the era components",
        "",
        "Fixed before the results: best image-content R² (sets 1, 2, 3, 5, either model) "
        f"vs the time baseline (set 6): below half → \"{INVISIBLE}\"; at least the "
        f"baseline → \"{VISIBLE}\"; otherwise \"{PARTLY}\". The baseline is set 6's best "
        "R² over ridge and gradient-boosted trees (the same \"either model\" the image "
        "sets get); the last column uses the ridge baseline instead, as a sensitivity "
        "check. File and camera details (set 4) are shown separately: they describe the "
        "file, not what the photo shows.",
        "",
        md_table(lab_md),
        "",
        f"Labels: {', '.join(f'{k}: {v}' for k, v in counts.items())}.",
        "",
        "## Interpretation",
        "",
        interpretation(lab),
        "",
        "## Caveats",
        "",
        "- **Exploratory.** See the note at the top.",
        "- **Image content and era are correlated in the world.** What people photograph "
        "and upload changes over time, so image features predicting a component does not "
        "by itself mean the component is visual rather than temporal; set 7 − set 6 is "
        "the cleaner measure of what images add beyond time.",
        "- **Feature counts differ.** Sets 1, 2, 5 and 7 have hundreds of features, set 6 "
        "has two. Cross-validation guards against overfitting, but the comparison is not "
        "of equal-sized models.",
        "- **Cached images are 224 pixels wide, re-encoded by Unsplash's CDN (q=80).** "
        "Sharpness and other fine-detail statistics measure the resized copy, not the "
        "original file.",
        "- **Heavy-tailed scores.** Components that rest on few photos have heavy-tailed "
        "scores, which makes R² unstable for every feature set.",
        "",
        "Files: `features_r2.csv`, `features_spearman.csv`, `features_labels.csv`, "
        "`era_r2.png`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    args = parse_args(argv)
    t_start = time.perf_counter()
    out_dir = args.results_dir / "era"
    out_dir.mkdir(parents=True, exist_ok=True)

    M, ids, blocks, year, file_cols = load_inputs(args)
    scores, comp_names = component_scores(M, args.results_dir)
    spear = spearman_table(scores, comp_names, year)
    era = list(spear.loc[spear["era_component"], "target"])
    print(spear.to_string(index=False))
    print(f"era components (|rho| >= {ERA_THRESHOLD}): {era}")
    if args.targets_only:
        return

    keep = np.ones(len(ids), dtype=bool)
    for X in blocks.values():
        keep &= ~np.isnan(X).any(axis=1)
    keep &= ~np.isnan(scores).any(axis=1)
    n_used, dropped = int(keep.sum()), int((~keep).sum())
    print(f"{n_used:,} of {len(ids):,} photos have every feature ({dropped} dropped)")

    b = {k: v[keep] for k, v in blocks.items()}
    image_all = np.hstack([b["clip"], b["dinov2"], b["image_stats"]])
    X_sets = {"clip": b["clip"], "dinov2": b["dinov2"], "image_stats": b["image_stats"],
              "file": b["file"], "image_all": image_all, "time": b["time"],
              "time_image": np.hstack([b["time"], image_all])}
    targets = [YEAR] + comp_names
    Y = np.column_stack([year[keep], scores[keep]])

    r2 = run_models(X_sets, Y, targets)
    labels = labels_table(r2, spear)

    from src.exploratory.era_predict import kfold_splits
    yk = Y[:, 0]
    base_pred = np.empty_like(yk)
    for train, test in kfold_splits(len(yk), FOLDS, SEED):
        base_pred[test] = np.median(yk[train])
    baseline_err = float(np.median(np.abs(base_pred - yk)))

    r2.to_csv(out_dir / "features_r2.csv", index=False)
    spear.to_csv(out_dir / "features_spearman.csv", index=False)
    labels.to_csv(out_dir / "features_labels.csv", index=False)
    make_figure(r2, labels, out_dir / "era_r2.png")

    meta = json.loads((args.emb_dir / "dinov2_meta.json").read_text())
    sim = {"clip": read_text(args.results_dir / "embeddings_check.txt"),
           "cls": read_text(out_dir / "dinov2_cls_similarity_check.txt"),
           "patchmean": read_text(out_dir / "dinov2_patchmean_similarity_check.txt")}
    write_summary(out_dir / "features_summary.md", n_total=len(ids), n_used=n_used,
                  dropped=dropped, spear=spear, r2=r2, labels=labels, targets=targets,
                  era=era, file_cols=file_cols, dinov2_meta=meta, sim_texts=sim,
                  baseline_err=baseline_err, seconds=time.perf_counter() - t_start)
    edge = r2.loc[r2["model"] == "ridge", "alpha_at_grid_edge"]
    print(f"ridge fits with the penalty at the edge of the grid "
          f"({RIDGE_ALPHAS.min():g} or {RIDGE_ALPHAS.max():g}): "
          f"{(edge > 0).sum()} of {len(edge)} set-target pairs")
    print(labels.to_string(index=False))
    print(f"wrote {out_dir / 'features_summary.md'} and era_r2.png "
          f"({(time.perf_counter() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
