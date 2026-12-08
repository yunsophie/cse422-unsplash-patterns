"""Stage 8: upload time. Do some components track when photos were uploaded?

Run from the project root (run_pipeline.py runs it after the visual test):

    conda run -n cse422 python scripts/08_era.py

For svd and svd-reg, the first 15 non-trivial components (numbered as in the
feature tests, counting the trivial one); see src/analysis/era.py:
  (a) Spearman correlation of each component's degree-adjusted photo scores
      with the upload date; the 3 strongest |rho| per method are flagged.
  (b) For each flagged component: the top 5 collections on each side, their
      sizes and median save lag (days from upload to save).
  (c) Held-out R^2 of three nested ridge models (CLIP; + photographer;
      + upload year one-hot), with the feature tests' folds, alpha selection
      and photographer reduction; and the gain from adding upload year.
  (d) The same component without the photos of the single collection with the
      largest weight on it: (a) and (c) again.

Reads data/processed/, results/decomposition/{svd,svd-reg}.npz, the raw
photos and collections files, and the CLIP embeddings. Writes results/era/:
correlations.csv, collections.csv, r2.csv, one_collection.csv, summary.txt.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import era  # noqa: E402
from src.analysis.features import load_clip, one_hot  # noqa: E402
from src.config import Config, add_config_args, config_from_args  # noqa: E402
from src.data import (  # noqa: E402
    clean_collections,
    find_collection_files,
    find_photo_files,
    read_collections,
    read_photos,
)
from src.decompose import load  # noqa: E402
from src.matrix import load_processed  # noqa: E402


def era_dir(cfg: Config) -> Path:
    return cfg.results_dir / "era"


def run(cfg: Config) -> None:
    t_start = time.perf_counter()
    out = era_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    M = load_processed(cfg.processed_dir).matrix
    A, ids = M.A, list(M.photo_ids)
    cids, titles = np.asarray(M.collection_ids), np.asarray(M.collection_titles)
    sizes = np.asarray(A.sum(axis=0)).ravel()

    photos = read_photos(find_photo_files(cfg.raw_dir))
    dates = era.upload_dates(photos, ids)
    raw, _ = clean_collections(read_collections(find_collection_files(cfg.raw_dir)),
                               keep_topics=cfg.keep_topics)
    pairs = raw[raw["photo_id"].isin(set(ids)) & raw["collection_id"].isin(set(cids))]
    lags = era.save_lags(pairs, dates, ids)
    clip = load_clip(cfg.embeddings_dir, ids)
    if clip is None:
        sys.exit("CLIP embeddings not found; run scripts/05_embed_clip.py first")
    users = photos.set_index("photo_id")["photographer_username"].reindex(ids).fillna("")
    blocks = era.model_blocks(clip, one_hot(users.to_numpy()), dates)

    corr_rows, coll_rows, r2_rows, one_rows = [], [], [], []
    for method in [m for m in era.METHODS if m in cfg.methods]:
        d = load(cfg.decomposition_dir / f"{method}.npz")
        scores, numbers = era.component_scores(d, A)
        corr = era.correlations(scores, numbers, dates).assign(method=method)
        corr_rows.append(corr)
        flagged = corr.index[corr["flagged"]].tolist()
        for c in flagged:
            t = era.top_collections(d.Vt[numbers[c] - 1], cids, titles, sizes, lags)
            coll_rows.append(t.assign(method=method, component=numbers[c]))
        r2 = era.nested_r2(blocks, scores[:, flagged], cfg.feature_folds, cfg.seed)
        r2_rows.append(r2.assign(method=method, component=[numbers[c] for c in flagged],
                                 spearman=corr.loc[flagged, "spearman"].to_numpy()))
        for c in flagged:
            v = d.Vt[numbers[c] - 1]
            res = era.one_collection_check(A, v, scores[:, c], dates, blocks,
                                           cfg.feature_folds, cfg.seed)
            j = res.pop("collection_index")
            one_rows.append({"method": method, "component": numbers[c],
                             "collection_id": cids[j], "title": str(titles[j]).strip(),
                             "size": int(sizes[j]), **res})
        print(f"{method}: flagged components {[numbers[c] for c in flagged]} "
              f"({time.perf_counter() - t_start:.0f}s)", flush=True)

    first = ["method", "component"]
    tables = {
        "correlations": pd.concat(corr_rows, ignore_index=True),
        "collections": pd.concat(coll_rows, ignore_index=True),
        "r2": pd.concat(r2_rows, ignore_index=True),
        "one_collection": pd.DataFrame(one_rows),
    }
    for name, df in tables.items():
        df[first + [c for c in df.columns if c not in first]].to_csv(out / f"{name}.csv",
                                                                     index=False)
    text = summary(tables, float(lags.median()), len(ids), cfg)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}/ in {time.perf_counter() - t_start:.0f}s")


def summary(t: dict, all_lag: float, n: int, cfg: Config) -> str:
    """Plain-language summary of the four steps."""
    corr, coll, r2, one = t["correlations"], t["collections"], t["r2"], t["one_collection"]
    lines = [
        "Upload time: do some components track when photos were uploaded?",
        "",
        f"{n:,} photos. Methods svd and svd-reg, first {era.N_COMPONENTS} non-trivial "
        "components. Components are numbered as in the feature tests, counting the trivial "
        "first component (so the first real component is 2).",
        "",
        "(a) Correlation with upload date (Spearman, degree-adjusted scores). The "
        f"{era.N_FLAGGED} strongest per method are flagged (*):",
    ]
    for m, g in corr.groupby("method", sort=False):
        lines.append(f"  {m:8s} " + "  ".join(f"{c}{'*' if f else ''}: {r:+.2f}" for c, r, f in
                                              zip(g["component"], g["spearman"], g["flagged"])))
    lines += ["", "(b) Flagged components: the 5 collections with the largest positive and "
              "negative loadings, with size (photos) and median save lag (days from upload to "
              f"save). For comparison, the median save lag over all collections is "
              f"{all_lag:.0f} days.", ""]
    for (m, c), g in coll.groupby(["method", "component"], sort=False):
        lines.append(f"  {m} {c}:")
        for side in ("positive", "negative"):
            items = [f"{r.title} ({r.size}, {r.median_save_lag_days:.0f} d)"
                     for r in g[g["side"] == side].itertuples()]
            lines.append(f"    {side}: " + "; ".join(items))
    lines += ["", "(c) How well each flagged component is predicted (held-out R^2, "
              f"{cfg.feature_folds}-fold cross-validation as in the feature tests): from CLIP "
              "alone, adding the photographer, then adding the upload year. The gain is what the "
              "upload year adds beyond the image and the photographer.", ""]
    for r in r2.itertuples():
        lines.append(f"  {r.method} {r.component} (rho {r.spearman:+.2f}): CLIP {r.clip:.3f}, "
                     f"+ photographer {r.clip_photographer:.3f}, + upload year "
                     f"{r.clip_photographer_year:.3f}  -> gain from upload year {r.gain_year:+.3f}")
    lines += ["", "(d) The same, without the photos of the single collection with the largest "
              "weight on the component (the decomposition is not refit):", ""]
    for o, r in zip(one.itertuples(), r2.itertuples()):
        lines.append(f"  {o.method} {o.component}: dropped \"{o.title}\" ({o.photos_dropped} "
                     f"photos). rho {r.spearman:+.2f} -> {o.spearman:+.2f}; gain from upload "
                     f"year {r.gain_year:+.3f} -> {o.gain_year:+.3f}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
