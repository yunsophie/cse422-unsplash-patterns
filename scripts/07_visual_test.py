"""Visual test: which clusters can be predicted from the photos' images?

Run from the project root, after scripts/06_cluster.py and scripts/05_embed_clip.py:

    conda run -n cse422 python scripts/07_visual_test.py

For each clustered method (svd-reg, svd, pca by default): load the CLIP
embeddings (data/embeddings/clip_vitb32.npy, aligned to photo_ids.txt; the 3
photos with NaN embeddings are dropped) and the cluster labels
(results/clusters/<method>/photo_clusters.csv), and run the visual test in
src/analysis/visual.py: one multinomial logistic regression with 5-fold
stratified cross-validation, per-cluster recall with a 95% bootstrap interval,
a shuffled-label control, and a label per cluster (visual / mixed / not
visual, with thresholds fixed in advance).

Robustness: the test is repeated for svd-reg using only photos in at least 10
collections (same cluster labels), and any cluster whose label changes is
reported.

Writes:
    results/visual/<method>/visual_test.csv   one row per cluster
    results/visual/<method>/confusion.png     row-normalized confusion matrix
    results/visual/<method>/overall.json      accuracy and balanced accuracy
    results/visual/robustness.csv             svd-reg labels, all vs >= 10 collections
    results/visual/summary.json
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

from src.analysis.visual import (  # noqa: E402
    NOT_VISUAL_UPPER,
    VISUAL_LOWER,
    confusion_plot,
    visual_test,
)
from src.config import Config, add_config_args, config_from_args, read_json, write_json  # noqa: E402
from src.matrix import load_matrix  # noqa: E402
from src.utils import load_embeddings  # noqa: E402

CLIP_FILE = "clip_vitb32.npy"  # in cfg.embeddings_dir (default data/embeddings/)


def load_labels(cfg: Config, method: str, photo_ids) -> np.ndarray:
    df = pd.read_csv(cfg.clusters_dir / method / "photo_clusters.csv", dtype={"photo_id": str},
                     keep_default_na=False)
    if list(df["photo_id"]) != list(photo_ids):
        raise ValueError(f"{method}: photo_clusters.csv is not in photo_ids.txt order")
    return df["cluster"].to_numpy()


def run_one(cfg, E, labels, K, mask, method, out_dir, title):
    t0 = time.perf_counter()
    table, overall, cm = visual_test(E[mask], labels[mask], K, cfg.visual_folds,
                                     cfg.visual_bootstrap, cfg.seed, n_jobs=cfg.visual_folds)
    overall["seconds"] = round(time.perf_counter() - t0, 1)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / "visual_test.csv", index=False)
        write_json(out_dir / "overall.json", overall)
        confusion_plot(cm, out_dir / "confusion.png", title)
    return table, overall


def print_result(name, table, overall):
    print(f"\n=== {name}: {overall['n_photos']:,} photos, {overall['seconds']:.0f}s ===")
    print(f"accuracy {overall['accuracy']:.3f}, balanced {overall['balanced_accuracy']:.3f} | "
          f"shuffled control: accuracy {overall['accuracy_shuffled']:.3f}, balanced "
          f"{overall['balanced_accuracy_shuffled']:.3f} | chance {overall['chance']:.3f}")
    print(table.to_string(index=False, float_format="{:.3f}".format))
    print("labels:", table["label"].value_counts().to_dict())


def run(cfg: Config) -> None:
    t_start = time.perf_counter()
    M = load_matrix(cfg.processed_dir)
    E, has_emb = load_embeddings(Path(cfg.embeddings_dir) / CLIP_FILE, M.photo_ids)
    print(f"Embeddings {E.shape}; dropping {int((~has_emb).sum())} photos with NaN embeddings. "
          f"Thresholds (fixed in advance): visual if recall CI lower end > {VISUAL_LOWER}, "
          f"not visual if upper end < {NOT_VISUAL_UPPER}, else mixed.")
    K = read_json(cfg.clusters_dir / "summary.json")["K"]
    counts = M.collections_per_photo()

    results = {}
    for method in cfg.cluster_methods:
        labels = load_labels(cfg, method, M.photo_ids)
        table, overall = run_one(cfg, E, labels, K, has_emb, method,
                                 cfg.visual_dir / method, f"{method}: cluster from image (K={K})")
        results[method] = {"overall": overall, "labels": table["label"].value_counts().to_dict()}
        print_result(method, table, overall)

    # Robustness: svd-reg on photos in >= visual_min_collections collections only.
    main = cfg.cluster_k_method
    labels = load_labels(cfg, main, M.photo_ids)
    full = pd.read_csv(cfg.visual_dir / main / "visual_test.csv")
    mask = has_emb & (counts >= cfg.visual_min_collections)
    sub_table, sub_overall = run_one(cfg, E, labels, K, mask, main, None, "")
    print_result(f"robustness: {main}, photos in >= {cfg.visual_min_collections} collections",
                 sub_table, sub_overall)
    robust = full[["cluster", "n_photos", "recall", "recall_lo", "recall_hi", "label"]].merge(
        sub_table[["cluster", "n_photos", "recall", "recall_lo", "recall_hi", "label"]],
        on="cluster", suffixes=("_all", "_min_collections"))
    robust["label_changed"] = robust["label_all"] != robust["label_min_collections"]
    robust.to_csv(cfg.visual_dir / "robustness.csv", index=False)
    changed = robust.loc[robust["label_changed"], "cluster"].tolist()
    print(f"\nRobustness: clusters whose label changes: {changed if changed else 'none'}")

    write_json(cfg.visual_dir / "summary.json", {
        "K": K, "thresholds": {"visual_lower": VISUAL_LOWER, "not_visual_upper": NOT_VISUAL_UPPER},
        "folds": cfg.visual_folds, "bootstrap": cfg.visual_bootstrap, "seed": cfg.seed,
        "n_dropped_nan": int((~has_emb).sum()), "methods": results,
        "robustness": {"method": main, "min_collections": cfg.visual_min_collections,
                       "n_photos": sub_overall["n_photos"], "overall": sub_overall,
                       "changed_clusters": changed},
        "seconds": round(time.perf_counter() - t_start, 1),
    })
    print(f"\nwrote {cfg.visual_dir}/ in {time.perf_counter() - t_start:.0f}s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
