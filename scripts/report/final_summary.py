"""Write results/final_summary.md from the saved results of the last steps.

Run from the project root, after scripts/report/count_components.py,
scripts/06_cluster.py and scripts/07_visual_test.py:

    conda run -n cse422 python scripts/report/final_summary.py

Reads only files under results/ (nothing is recomputed):
    components_k150.json, clusters/summary.json, clusters/k_selection.csv,
    clusters/<method>/clusters.csv, visual/summary.json,
    visual/<method>/visual_test.csv, visual/robustness.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.visual import NOT_VISUAL_UPPER, VISUAL_LOWER  # noqa: E402
from src.config import Config, add_config_args, config_from_args, read_json  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    """A pandas DataFrame as a GitHub-flavored markdown table."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return "\n".join(lines)


def short_words(words: str, n: int = 6) -> str:
    return ", ".join(str(words).split(", ")[:n])


def build(cfg: Config) -> str:
    res = cfg.results_dir
    comps = read_json(res / "components_k150.json")
    cl = read_json(cfg.clusters_dir / "summary.json")
    vis = read_json(cfg.visual_dir / "summary.json")
    k_table = pd.read_csv(cfg.clusters_dir / "k_selection.csv")
    K, main = cl["K"], cl["k_method"]
    out = ["# Final summary: clusters and the visual test", ""]

    # Part 0
    out += ["## How many components are real (k = 150, for the report only)", "",
            f"Noise comparison against {comps['n_null']} shuffled matrices with the same photo "
            "counts and collection sizes. A component is above noise if its singular value "
            "beats the largest singular value at the same rank over all shuffles. pca's "
            "component 1 is its popularity component (correlation 0.94 with photo count, below "
            "the noise maximum), so all counts start from the first non-trivial component. "
            "These counts were not used to choose the number of clusters.", ""]
    rows = []
    for m, c in comps["methods"].items():
        rows.append({"method": m, "non-trivial computed": c["non_trivial_computed"],
                     "leading above noise": c["leading_above_noise"],
                     "all above noise": "yes" if c["all_above_noise"] else "no"})
    out += [md_table(pd.DataFrame(rows)), ""]
    if all(c["all_above_noise"] for c in comps["methods"].values()):
        out += ["Every non-trivial component up to k = 150 is above noise for every method, so "
                "this comparison does not find where the real structure ends (k was not raised "
                "further).", ""]

    # Part A
    t = k_table.copy()
    t["mean ARI"] = t["mean_ari"].map("{:.3f}".format)
    t["s.d."] = t["sd_ari"].map("{:.3f}".format)
    t["min"] = t["min_ari"].map("{:.3f}".format)
    out += ["## Choosing the number of clusters K", "",
            f"Stability of {main} clusterings: k-means (n_init = {cl['n_init']}) on the first "
            f"K - 1 non-trivial components with each photo's scores scaled to unit length; "
            f"mean adjusted Rand index (ARI) between clusterings of {cl['splits']} random "
            "split-halves of the collections, on the shared photos. Rule (fixed in advance): "
            f"the highest mean ARI, or the smallest K within {cl['k_tol']} of it.", "",
            md_table(t[["K", "mean ARI", "s.d.", "min"]]), "",
            f"**Chosen K = {K}**, used for every method.", ""]

    # Per method
    out += ["## Results by method", "",
            f"Visual test: one multinomial logistic regression predicting the cluster from the "
            f"photo's CLIP image embedding ({vis['folds']}-fold stratified cross-validation, "
            f"{vis['n_dropped_nan']} photos without embeddings dropped). A cluster is *visual* "
            f"if the lower end of its 95% bootstrap interval for recall is above {VISUAL_LOWER}, "
            f"*not visual* if the upper end is below {NOT_VISUAL_UPPER}, and *mixed* otherwise "
            "(thresholds fixed before the test was run). Chance balanced accuracy is "
            f"1/K = {1 / K:.3f}.", ""]
    rows = []
    for m in cl["methods"]:
        s = cl["stability"][m]
        o = vis["methods"][m]["overall"]
        lab = vis["methods"][m]["labels"]
        rows.append({
            "method": m,
            "cluster stability (mean ARI)": f"{s['mean_ari']:.3f} ± {s['sd_ari']:.3f}",
            "balanced accuracy": f"{o['balanced_accuracy']:.3f}",
            "shuffled control": f"{o['balanced_accuracy_shuffled']:.3f}",
            "visual": lab.get("visual", 0), "mixed": lab.get("mixed", 0),
            "not visual": lab.get("not visual", 0),
        })
    out += [md_table(pd.DataFrame(rows)), ""]

    out += ["## Agreement between methods", "",
            "Adjusted Rand index between the clusterings of all photos (1 = identical, 0 = no "
            "more agreement than chance):", ""]
    out += [f"- {k}: {v:.3f}" for k, v in cl["agreement"].items()] + [""]

    # svd-reg cluster table
    clusters = pd.read_csv(cfg.clusters_dir / main / "clusters.csv")
    visual = pd.read_csv(cfg.visual_dir / main / "visual_test.csv")
    t = visual.merge(clusters[["cluster", "top_words", "median_collections", "coherence_ratio"]],
                     on="cluster").sort_values("recall", ascending=False)
    words = dict(zip(clusters["cluster"], clusters["top_words"]))
    table = pd.DataFrame({
        "cluster": t["cluster"],
        "top title words": t["top_words"].map(short_words),
        "size": t["n_photos"].map("{:,}".format),
        "median collections": t["median_collections"].map("{:.0f}".format),
        "recall [95% CI]": [f"{r:.2f} [{lo:.2f}, {hi:.2f}]"
                            for r, lo, hi in zip(t["recall"], t["recall_lo"], t["recall_hi"])],
        "label": t["label"],
        "keyword coherence": t["coherence_ratio"].map("{:.2f}".format),
        "most confused with": [f"{c} ({short_words(words[c], 3)}; {s:.0%})"
                               for c, s in zip(t["most_confused_with"], t["confused_share"])],
    })
    out += [f"## {main} clusters, sorted by recall", "",
            "Size counts photos with embeddings. Median collections: the median number of "
            "collections the cluster's photos are in (high = popular photos). Keyword "
            "coherence: mean keyword Jaccard similarity of random photo pairs in the cluster "
            "divided by the same for random groups of the same size (keywords.tsv000, not "
            "used by the method; 1 = no more shared keywords than random). Most confused with: "
            "the cluster the classifier most often predicts instead, and the share of photos.",
            "", md_table(table), ""]

    # Robustness
    rb = pd.read_csv(cfg.visual_dir / "robustness.csv")
    r = vis["robustness"]
    rtable = pd.DataFrame({
        "cluster": rb["cluster"],
        "recall (all)": [f"{a:.2f} [{lo:.2f}, {hi:.2f}]" for a, lo, hi in
                         zip(rb["recall_all"], rb["recall_lo_all"], rb["recall_hi_all"])],
        "label (all)": rb["label_all"],
        f"recall (>= {r['min_collections']} collections)": [
            f"{a:.2f} [{lo:.2f}, {hi:.2f}]" for a, lo, hi in
            zip(rb["recall_min_collections"], rb["recall_lo_min_collections"],
                rb["recall_hi_min_collections"])],
        "label (subset)": rb["label_min_collections"],
    })
    changed = r["changed_clusters"]
    out += ["## Robustness", "",
            f"The visual test for {main} repeated using only the {r['n_photos']:,} photos in at "
            f"least {r['min_collections']} collections (same cluster labels). Balanced accuracy "
            f"{r['overall']['balanced_accuracy']:.3f} (shuffled control "
            f"{r['overall']['balanced_accuracy_shuffled']:.3f}). "
            + (f"Labels change for cluster(s) {', '.join(map(str, changed))}."
               if changed else "No cluster's label changes."), "",
            md_table(rtable), ""]
    return "\n".join(out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    cfg = config_from_args(parser.parse_args(argv))
    path = cfg.results_dir / "final_summary.md"
    path.write_text(build(cfg), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
