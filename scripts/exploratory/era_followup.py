"""POST HOC follow-up to scripts/exploratory/era_features.py, added after seeing its results.

Run from the project root, main environment, after scripts/exploratory/era_features.py:

    conda run -n cse422 python scripts/exploratory/era_followup.py

The original decision rule compared total R². Each component mixes subject
content and era, so total R² is dominated by subject content. This asks
instead what time adds beyond image content, and looks at the four
components of interest more directly:

  A. R²(set 5 + time) − R²(set 5) for every component, with time entered
     linearly (decimal year + portrait, as in set 6) and non-linearly
     (one-hot upload year-quarter + portrait). Ridge, same folds as before.
  B. For FOCUS components: the 10 collections with the largest positive and
     negative loadings (raw Vt, as src.analysis.spectrum.top_titles), with
     sizes, and the median upload year of the 300 highest- and 300
     lowest-scoring photos (degree-adjusted scores).
  C. Collections whose titles contain "editorial", "feed", "featured", "new"
     or "unused" (whole word, any case): how many, and the mean score of
     their photos on the FOCUS components compared with all photos.
  D. File and camera features with camera-make spellings merged
     (src.exploratory.file_features.MAKE_ALIASES), ridge and gradient-boosted
     trees on every target; the original set 4 rows are kept for comparison.

Component numbers are this report's: c1 = first non-trivial component (the
pipeline's summaries count the trivial one, so "svd c5" is their component 6).

Writes results/era/followup_*.csv and replaces the section between the
followup markers in results/era/features_summary.md (inserted before
"## Caveats" the first time). The original sections are not changed.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exploratory.era_posthoc import (  # noqa: E402
    extreme_photo_median,
    keyword_collections,
    one_hot,
    top_loadings,
    year_quarter,
)
from src.exploratory.era_predict import FOLDS, SEED, cv_evaluate  # noqa: E402
from src.exploratory.file_features import MAKE_ALIASES, file_features  # noqa: E402
from src.data import find_photo_files, read_photos  # noqa: E402
from src.decompose import load  # noqa: E402
from src.utils import f3  # noqa: E402

_spec = importlib.util.spec_from_file_location("era_features",
                                               Path(__file__).with_name("era_features.py"))
ef = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ef)

FOCUS = ["svd c5", "svd c7", "svd c8", "svd-reg c4"]
KEYWORDS = ["editorial", "feed", "featured", "new", "unused"]
N_TITLES = 10
N_EXTREME = 300
START, END = "<!-- followup:start -->", "<!-- followup:end -->"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "unsplash-lite")
    p.add_argument("--emb-dir", type=Path, default=ROOT / "data" / "embeddings")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return p.parse_args(argv)


def sf3(x) -> str:
    return "" if pd.isna(x) else f"{x:+.3f}"


def split_name(name: str) -> tuple[str, int]:
    method, c = name.rsplit(" c", 1)
    return method, int(c)


# --- A. What time adds beyond image content -----------------------------------------------


def time_added(X5, time_lin, time_nl, S, names) -> pd.DataFrame:
    """Ridge R² for set 5, 5 + linear time, 5 + non-linear time, and each time set alone."""
    runs = {"img": X5, "img_lin": np.hstack([X5, time_lin]), "img_nl": np.hstack([X5, time_nl]),
            "nl": time_nl}
    res = {}
    for key, X in runs.items():
        t0 = time.perf_counter()
        res[key] = cv_evaluate("ridge", X, S, FOLDS, SEED)
        print(f"  A: ridge {key:<8} {X.shape[1]:>5} features {time.perf_counter() - t0:6.1f}s",
              flush=True)
    out = pd.DataFrame({"target": names})
    for key, r in res.items():
        out[f"r2_{key}"] = r["r2"].to_numpy()
        out[f"r2_{key}_shuffled"] = r["r2_shuffled"].to_numpy()
    out["adds_linear"] = out["r2_img_lin"] - out["r2_img"]
    out["adds_nonlinear"] = out["r2_img_nl"] - out["r2_img"]
    return out


# --- B. Loadings and extremes ---------------------------------------------------------------


def loadings_and_extremes(M, results_dir, S_all, names, year):
    sizes = np.asarray(M.A.sum(axis=0)).ravel()
    load_rows, ext_rows = [], []
    for name in FOCUS:
        method, c = split_name(name)
        d = load(results_dir / "decomposition" / f"{method}.npz")
        j = d.nontrivial(c)[c - 1]
        t = top_loadings(d.Vt[j], M.collection_titles, sizes, N_TITLES)
        t.insert(0, "target", name)
        t.insert(1, "pipeline_component", j + 1)
        load_rows.append(t)
        e = extreme_photo_median(S_all[:, names.index(name)], year, N_EXTREME)
        ext_rows.append({"target": name, "pipeline_component": j + 1,
                         "median_year_high": e["high"], "median_year_low": e["low"],
                         "n_each_end": e["n"]})
    return pd.concat(load_rows, ignore_index=True), pd.DataFrame(ext_rows)


# --- C. Feed-like collection titles ------------------------------------------------------------


def keyword_scores(M, S_all, names):
    A = M.A.tocsc()
    titles = np.asarray(M.collection_titles, dtype=object)
    sizes = np.asarray(A.sum(axis=0)).ravel()
    cols = [names.index(n) for n in FOCUS]
    mean_all, sd_all = S_all[:, cols].mean(axis=0), S_all[:, cols].std(axis=0)
    masks = {k: keyword_collections(titles, k) for k in KEYWORDS}
    masks["any of the five"] = np.logical_or.reduce(list(masks.values()))
    rows, examples = [], {}
    for k, m in masks.items():
        in_photo = np.asarray(A[:, m].sum(axis=1)).ravel() > 0
        row = {"keyword": k, "collections": int(m.sum()), "photos": int(in_photo.sum())}
        for n, c, mu, sd in zip(FOCUS, cols, mean_all, sd_all):
            g = S_all[in_photo, c].mean() if in_photo.any() else np.nan
            row[f"{n} mean"] = g
            row[f"{n} diff_sd"] = (g - mu) / sd
        rows.append(row)
        top = np.flatnonzero(m)[np.argsort(-sizes[m])][:6]
        examples[k] = "; ".join(f"{str(titles[i]).strip()} ({int(sizes[i])})" for i in top)
    all_row = {"keyword": "all photos", "collections": len(titles), "photos": S_all.shape[0]}
    for n, mu in zip(FOCUS, mean_all):
        all_row[f"{n} mean"], all_row[f"{n} diff_sd"] = mu, 0.0
    rows.append(all_row)
    return pd.DataFrame(rows), examples


# --- D. Merged camera makes ------------------------------------------------------------------------


def merged_file_rows(X_file_merged, Y, targets) -> pd.DataFrame:
    rows = []
    for model in ["ridge", "hgb"]:
        t0 = time.perf_counter()
        r = cv_evaluate(model, X_file_merged, Y, FOLDS, SEED)
        r["target"], r["model"] = targets, model
        rows.append(r)
        print(f"  D: {model:<5} file + camera (merged makes) {time.perf_counter() - t0:6.1f}s",
              flush=True)
    return pd.concat(rows, ignore_index=True).drop(columns="target_index")


# --- Markdown --------------------------------------------------------------------------------------


def section(A_tab, era, spear, cells, loads, ext, kw, examples, D_tab, orig4, merged_cols,
            all_median, n_used) -> str:
    md = ef.md_table
    rho = dict(zip(spear["target"], spear["spearman_upload_date"]))
    a_md = pd.DataFrame({
        "component": [t + (" *" if t in era else "") for t in A_tab["target"]],
        "Spearman": [f"{rho[t]:+.2f}" for t in A_tab["target"]],
        "R² set 5": A_tab["r2_img"].map(f3),
        "R² 5 + linear time": A_tab["r2_img_lin"].map(f3),
        "R² 5 + non-linear time": A_tab["r2_img_nl"].map(f3),
        "time adds (linear)": A_tab["adds_linear"].map(sf3),
        "time adds (non-linear)": A_tab["adds_nonlinear"].map(sf3),
        "R² non-linear time alone": A_tab["r2_nl"].map(f3),
        "shuffled R² (5 + non-linear)": A_tab["r2_img_nl_shuffled"].map(sf3),
    })
    lines = [
        START,
        "## Added after seeing the results (post hoc)",
        "",
        "> **Not part of the plan.** Everything in this section was added after the "
        "results above were seen (`scripts/exploratory/era_followup.py`). The decision rule above "
        "compared **total** R². Each component mixes subject content and era, so total R² "
        "is dominated by subject content: image features predict almost every component "
        "well (R² 0.4–0.9) whether or not it tracks time. Whether time carries information "
        "that images cannot see is asked more directly by R²(image content + time) − "
        "R²(image content). The decision-rule section is unchanged.",
        "",
        "### A. What time adds beyond image content",
        "",
        f"Ridge, same 5 folds (seed {SEED}), {n_used:,} photos. Image content = set 5 "
        "(CLIP + DINOv2 + image statistics). Linear time = decimal upload year + portrait "
        "(set 6, so 5 + linear time is set 7). Non-linear time = one-hot upload "
        f"year-quarter ({cells['n']} cells, {cells['min']} to {cells['max']:,} photos each, "
        f"{cells['first']} to {cells['last']}) + portrait; it can fit a bounded period, "
        "not only a trend. `*` = era component (|Spearman| ≥ 0.4).",
        "",
        md(a_md),
        "",
        "### B. Collections and upload years at each end",
        "",
        f"Top {N_TITLES} collections by raw loading (Vt, as in the pipeline's "
        "`top_titles`); size = photos in the collection after cleaning. Median upload "
        f"year of the {N_EXTREME} highest- and {N_EXTREME} lowest-scoring photos "
        f"(degree-adjusted scores); all photos: {all_median:.1f}.",
        "",
    ]
    for name in FOCUS:
        e = ext[ext["target"] == name].iloc[0]
        L = loads[loads["target"] == name]
        pos, neg = L[L["side"] == "positive"], L[L["side"] == "negative"]
        t = pd.DataFrame({
            "rank": pos["rank"].to_numpy(),
            "positive: title (size)": [f"{ti} ({sz})" for ti, sz in zip(pos["title"], pos["size"])],
            "negative: title (size)": [f"{ti} ({sz})" for ti, sz in zip(neg["title"], neg["size"])],
        })
        lines += [
            f"**{name}** (pipeline component {int(e['pipeline_component'])}; Spearman with "
            f"upload date {rho[name]:+.2f}). Median upload year: highest-scoring "
            f"{N_EXTREME} photos **{e['median_year_high']:.1f}**, lowest-scoring "
            f"{N_EXTREME} **{e['median_year_low']:.1f}**.",
            "",
            md(t),
            "",
        ]
    kw_md = pd.DataFrame({
        "keyword": kw["keyword"],
        "collections": kw["collections"].map("{:,}".format),
        "photos": kw["photos"].map("{:,}".format),
        **{f"{n}: mean (diff in s.d.)": [f"{m:+.5f} ({z:+.2f})" for m, z in
                                         zip(kw[f"{n} mean"], kw[f"{n} diff_sd"])]
           for n in FOCUS},
    })
    lines += [
        "### C. Collections named like site feeds",
        "",
        "Collections whose title contains the keyword as a whole word, any case. Photos = "
        "photos in at least one such collection; each is counted once. Means are of "
        "degree-adjusted scores; the difference from the all-photo mean is in standard "
        "deviations of that component's scores. Whole-word matching still catches "
        "unrelated titles (\"new york\"), so check the examples.",
        "",
        md(kw_md),
        "",
        "Largest matching collections (size):",
        "",
    ]
    lines += [f"- **{k}**: {v if v else '(none)'}" for k, v in examples.items()]
    o = orig4.set_index(["target", "model"])
    d = D_tab.set_index(["target", "model"])
    targets = list(dict.fromkeys(D_tab["target"]))
    d_md = pd.DataFrame({
        "target": [t + (" *" if t in era else "") for t in targets],
        "ridge: original": [f3(o.at[(t, "ridge"), "r2"]) for t in targets],
        "ridge: merged": [f3(d.at[(t, "ridge"), "r2"]) for t in targets],
        "hgb: original": [f3(o.at[(t, "hgb"), "r2"]) for t in targets],
        "hgb: merged": [f3(d.at[(t, "hgb"), "r2"]) for t in targets],
        "shuffled, merged (ridge / hgb)": [f"{sf3(d.at[(t, 'ridge'), 'r2_shuffled'])} / "
                                           f"{sf3(d.at[(t, 'hgb'), 'r2_shuffled'])}"
                                           for t in targets],
    })
    aliases = "; ".join(f"{k} → {v}" for k, v in MAKE_ALIASES.items())
    lines += [
        "",
        "### D. File and camera details with merged camera makes",
        "",
        f"Same as set 4, but with camera-make spellings merged before choosing the top 20 "
        f"({aliases}). Makes now: "
        + ", ".join(f"`{c}`" for c in merged_cols if c.startswith("make_")) + ". "
        "Still not merged: \"pentax\" / \"pentax corporation\", \"leica\" / \"leica camera "
        "ag\", \"fujica\" (an old Fuji camera brand, 3 photos), and a few DJI and Samsung "
        "spellings with 1 to 5 photos. Only these rows were rerun; the tables above still "
        "show the original set 4.",
        "",
        md(d_md),
        "",
        "Files: `followup_time_added.csv`, `followup_loadings.csv`, `followup_extremes.csv`, "
        "`followup_keywords.csv`, `followup_file_merged.csv`.",
        END,
    ]
    return "\n".join(lines)


def insert_section(summary: Path, text: str) -> None:
    s = summary.read_text(encoding="utf-8")
    if START in s and END in s:
        before, rest = s.split(START, 1)
        after = rest.split(END, 1)[1]
        s = before + text + after
    elif "## Caveats" in s:
        s = s.replace("## Caveats", text + "\n\n## Caveats", 1)
    else:
        s = s.rstrip("\n") + "\n\n" + text + "\n"
    summary.write_text(s, encoding="utf-8")


def main(argv=None) -> None:
    args = parse_args(argv)
    t_start = time.perf_counter()
    out_dir = args.results_dir / "era"
    summary = out_dir / "features_summary.md"
    if not summary.exists():
        sys.exit(f"{summary} not found: run scripts/exploratory/era_features.py first")

    M, ids, blocks, year, _ = ef.load_inputs(args)
    S_all, names = ef.component_scores(M, args.results_dir)
    spear = ef.spearman_table(S_all, names, year)
    era = set(spear.loc[spear["era_component"], "target"])

    photos = read_photos(find_photo_files(args.raw_dir)).set_index("photo_id").reindex(ids)
    yq = year_quarter(photos["photo_submitted_at"].to_numpy())
    yq_X, yq_cats = one_hot(yq)
    file_merged = file_features(photos.reset_index(), ids, merge_makes=True)
    merged_cols = [c for c in file_merged.columns if c != "photo_id"]

    keep = np.ones(len(ids), dtype=bool)
    for X in blocks.values():
        keep &= ~np.isnan(X).any(axis=1)
    keep &= ~np.isnan(S_all).any(axis=1) & ~np.isnan(yq_X).any(axis=1)
    n_used = int(keep.sum())
    print(f"{n_used:,} of {len(ids):,} photos used")

    b = {k: v[keep] for k, v in blocks.items()}
    X5 = np.hstack([b["clip"], b["dinov2"], b["image_stats"]])
    portrait = b["time"][:, 1:2]
    time_nl = np.hstack([yq_X[keep], portrait])
    counts = yq_X[keep].sum(axis=0)
    cells = {"n": len(yq_cats), "min": int(counts.min()), "max": int(counts.max()),
             "first": yq_cats[0], "last": yq_cats[-1]}

    A_tab = time_added(X5, b["time"], time_nl, S_all[keep], names)
    # Consistency with the original run: set 5 and set 7 ridge must match features_r2.csv.
    orig = pd.read_csv(out_dir / "features_r2.csv")
    for key, set_name in (("r2_img", "image_all"), ("r2_img_lin", "time_image")):
        ref = orig[(orig["set"] == set_name) & (orig["model"] == "ridge")].set_index("target")
        diff = np.abs(A_tab[key].to_numpy() - ref.loc[names, "r2"].to_numpy()).max()
        if diff > 1e-6:
            sys.exit(f"{key} differs from features_r2.csv by {diff:.2e}; rerun era_features.py")

    loads, ext = loadings_and_extremes(M, args.results_dir, S_all, names, year)
    kw, examples = keyword_scores(M, S_all, names)

    targets = [ef.YEAR] + names
    Y = np.column_stack([year[keep], S_all[keep]])
    D_tab = merged_file_rows(file_merged[merged_cols].to_numpy(float)[keep], Y, targets)
    orig4 = orig[orig["set"] == "file"][["target", "model", "r2", "r2_shuffled"]]

    A_tab.to_csv(out_dir / "followup_time_added.csv", index=False)
    loads.to_csv(out_dir / "followup_loadings.csv", index=False)
    ext.to_csv(out_dir / "followup_extremes.csv", index=False)
    kw.to_csv(out_dir / "followup_keywords.csv", index=False)
    D_tab.to_csv(out_dir / "followup_file_merged.csv", index=False)
    text = section(A_tab, era, spear, cells, loads, ext, kw, examples, D_tab, orig4,
                   merged_cols, float(np.nanmedian(year)), n_used)
    insert_section(summary, text)
    print(f"updated {summary} ({(time.perf_counter() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
