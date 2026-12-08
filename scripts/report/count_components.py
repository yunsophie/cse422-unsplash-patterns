"""How many components are real? Noise comparison at a large k (for the report only).

Run from the project root (after scripts/01_clean.py):

    conda run -n cse422 python scripts/report/count_components.py            # k = 150
    conda run -n cse422 python scripts/report/count_components.py --k 100 --method svd

For svd, svd-reg and pca (by default), computes the top k components of the
real matrix and of n_null shuffled matrices with the same photo counts and
collection sizes (src/analysis/null.py), and counts the non-trivial components
above noise: those whose singular value beats the largest singular value at
the same rank over all shuffles. pca's component 1 is its popularity
component (n_trivial = 1), so its counts start at component 2.

These counts describe the data; they are NOT used to choose the number of
clusters (see scripts/06_cluster.py).

Writes:
    results/null_comparison_k150.png   real vs. null-maximum singular values by rank
    results/components_k150.json       counts per method
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.null import null_spectrum, parallel_analysis  # noqa: E402
from src.analysis.spectrum import null_comparison_plot  # noqa: E402
from src.config import add_config_args, config_from_args, write_json  # noqa: E402
from src.decompose import get_fit  # noqa: E402
from src.matrix import load_matrix  # noqa: E402

DEFAULT_K = 150
DEFAULT_METHODS = ("svd", "svd-reg", "pca")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    k = args.k if args.k is not None else DEFAULT_K
    methods = cfg.methods if args.method is not None else DEFAULT_METHODS

    A = load_matrix(cfg.processed_dir).A
    print(f"Matrix {A.shape[0]:,} x {A.shape[1]:,}; k = {k}; {cfg.n_null} shuffled matrices; "
          f"methods: {', '.join(methods)}")
    tables, counts = {}, {}
    for method in methods:
        t0 = time.perf_counter()
        fit = get_fit(method, cfg.reg_scale)
        decomp = fit(A, k, cfg.seed)
        null = null_spectrum(A, fit, k, cfg.n_null, cfg.seed)
        table, summary = parallel_analysis(decomp.s, null, decomp.n_trivial)
        tables[method] = table
        n_nontrivial = k - decomp.n_trivial
        nt = table[~table["trivial"]]
        below = nt.loc[~nt["above_noise"], "component"]
        counts[method] = {
            "k": k,
            "n_trivial": decomp.n_trivial,
            "non_trivial_computed": n_nontrivial,
            "above_noise": summary["n_above"],
            "leading_above_noise": summary["n_leading"],
            "all_above_noise": summary["n_above"] == n_nontrivial,
            "first_component_not_above_noise": int(below.iloc[0]) if len(below) else None,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        c = counts[method]
        print(f"[{method}] leading above noise: {c['leading_above_noise']} of {n_nontrivial} "
              f"non-trivial (total above: {c['above_noise']}; first not above: component "
              f"{c['first_component_not_above_noise']}); {c['seconds']:.0f}s")
        if c["all_above_noise"]:
            print(f"[{method}] NOTE: all {n_nontrivial} non-trivial components are above noise "
                  f"at k = {k}; not raising k further.")

    plot = cfg.results_dir / f"null_comparison_k{k}.png"
    null_comparison_plot(tables, plot)
    write_json(cfg.results_dir / f"components_k{k}.json",
               {"n_null": cfg.n_null, "seed": cfg.seed, "methods": counts})
    print(f"wrote {plot} and {cfg.results_dir / f'components_k{k}.json'}")


if __name__ == "__main__":
    main()
