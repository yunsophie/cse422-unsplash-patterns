"""Choose the number of clusters K, cluster photos, and describe the clusters.

Run from the project root, after scripts/run_pipeline.py (needs
data/processed/ and results/decomposition/<method>.npz):

    conda run -n cse422 python scripts/06_cluster.py

Part A, choosing K (decided before the visual test):
  For each candidate K (default 6, 8, 10, 12, 15, 20), using svd-reg: take the
  first K - 1 non-trivial components, scale each photo's scores to unit
  length, run k-means (n_init = 20, fixed seed), and measure stability as the
  mean adjusted Rand index over 5 random splits of the collections into
  halves (decomposition and k-means refit on each half, compared on the
  shared photos). The K with the highest stability is chosen; if another K
  is within 0.02 of it, the smallest such K. The same K is used for every
  method. (The noise-comparison counts are NOT used here.)

Part B, clustering (svd-reg, svd and pca by default; pca skips its
popularity component 1): cluster each method's full-data scores with K, then
describe each cluster: size, median collection count of its photos, the 10
most common title words of its collections, the 5 collections most
concentrated in it, and keyword coherence (keywords.tsv000, never used by the
methods). Also the cluster stability at K for each method, and the agreement
(ARI) between svd-reg and each other method.

Writes:
    results/clusters/k_selection.csv          stability per K (svd-reg)
    results/clusters/k_selection_splits.csv   ARI per K and split
    results/clusters/<method>/clusters.csv    one row per cluster
    results/clusters/<method>/photo_clusters.csv   photo_id, cluster
    results/clusters/<method>/gallery.html    20 central photos per cluster
    results/clusters/summary.json             chosen K, stability, agreement
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.cluster import (  # noqa: E402
    central_photos,
    choose_k,
    cluster_features,
    cluster_gallery_html,
    describe_clusters,
    kmeans_labels,
    split_half_ari,
    stability_summary,
)
from src.config import Config, add_config_args, config_from_args, write_json  # noqa: E402
from src.data import find_files, keyword_sets, read_keywords  # noqa: E402
from src.decompose import get_fit, load  # noqa: E402
from src.matrix import load_processed  # noqa: E402


def choose_number_of_clusters(cfg: Config, A) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    """Part A: stability of each candidate K with cfg.cluster_k_method; the chosen K."""
    t0 = time.perf_counter()
    per_split = split_half_ari(A, get_fit(cfg.cluster_k_method, cfg.reg_scale),
                               cfg.cluster_k_candidates, cfg.cluster_splits, cfg.seed,
                               cfg.cluster_n_init)
    summary = stability_summary(per_split)
    K = choose_k(summary, cfg.cluster_k_tol)
    print(f"\n=== Part A: choosing K ({cfg.cluster_k_method}, {cfg.cluster_splits} split-halves, "
          f"{time.perf_counter() - t0:.0f}s) ===")
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    print(f"Chosen K = {K} (highest mean ARI; smallest K within {cfg.cluster_k_tol} of the best)")
    return K, summary, per_split


def run(cfg: Config) -> None:
    t_start = time.perf_counter()
    data = load_processed(cfg.processed_dir)
    M = data.matrix
    out = cfg.clusters_dir
    out.mkdir(parents=True, exist_ok=True)

    K, k_table, k_splits = choose_number_of_clusters(cfg, M.A)
    k_table.to_csv(out / "k_selection.csv", index=False)
    k_splits.to_csv(out / "k_selection_splits.csv", index=False)

    t0 = time.perf_counter()
    sets = keyword_sets(read_keywords(find_files(cfg.raw_dir, "keywords")), M.photo_ids)
    print(f"\nkeywords loaded for {len(sets):,} photos ({time.perf_counter() - t0:.0f}s)")
    photo_counts = M.collections_per_photo()

    labels, stability = {}, {}
    for method in cfg.cluster_methods:
        t0 = time.perf_counter()
        decomp = load(cfg.decomposition_dir / f"{method}.npz")
        X = cluster_features(decomp, K - 1)
        labels[method] = kmeans_labels(X, K, cfg.seed, cfg.cluster_n_init)

        if method == cfg.cluster_k_method:
            row = k_table[k_table["K"] == K].iloc[0]
        else:
            row = stability_summary(split_half_ari(
                M.A, get_fit(method, cfg.reg_scale), [K], cfg.cluster_splits, cfg.seed,
                cfg.cluster_n_init)).iloc[0]
        stability[method] = {"mean_ari": float(row["mean_ari"]), "sd_ari": float(row["sd_ari"]),
                             "min_ari": float(row["min_ari"])}

        table = describe_clusters(
            M.A, labels[method], K, M.collection_titles, photo_counts, sets,
            cfg.cluster_top_words, cfg.cluster_top_collections, cfg.coherence_pairs,
            cfg.coherence_baseline_groups, cfg.seed)
        mdir = out / method
        mdir.mkdir(parents=True, exist_ok=True)
        table.to_csv(mdir / "clusters.csv", index=False)
        pd.DataFrame({"photo_id": M.photo_ids, "cluster": labels[method]}).to_csv(
            mdir / "photo_clusters.csv", index=False)
        central = central_photos(X, labels[method], K, cfg.cluster_gallery_photos)
        heading = (f"K = {K} clusters of {M.shape[0]:,} photos; features: first {K - 1} "
                   f"non-trivial components, rows scaled to unit length; stability (mean ARI "
                   f"over {cfg.cluster_splits} split-halves) {stability[method]['mean_ari']:.3f}")
        (mdir / "gallery.html").write_text(
            cluster_gallery_html(method, table, central, data.photos, heading), encoding="utf-8")

        print(f"\n=== Part B: {method} (K = {K}, stability {stability[method]['mean_ari']:.3f} "
              f"± {stability[method]['sd_ari']:.3f}; {time.perf_counter() - t0:.0f}s) ===")
        print(table[["cluster", "n_photos", "median_collections", "coherence_ratio",
                     "top_words"]].to_string(index=False, float_format="{:.2f}".format,
                                             max_colwidth=70))

    main = cfg.cluster_k_method
    agreement = {f"{main} vs {m}": float(adjusted_rand_score(labels[main], labels[m]))
                 for m in cfg.cluster_methods if m != main}
    print("\n=== Agreement between methods (ARI on all photos) ===")
    for k, v in agreement.items():
        print(f"  {k}: {v:.3f}")
    write_json(out / "summary.json", {
        "K": K, "k_method": main, "k_candidates": list(cfg.cluster_k_candidates),
        "k_tol": cfg.cluster_k_tol, "splits": cfg.cluster_splits, "n_init": cfg.cluster_n_init,
        "seed": cfg.seed, "methods": list(cfg.cluster_methods), "stability": stability,
        "agreement": agreement, "clean_settings": data.clean_config["settings"],
        "seconds": round(time.perf_counter() - t_start, 1),
    })
    print(f"\nwrote {out}/ in {time.perf_counter() - t_start:.0f}s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
