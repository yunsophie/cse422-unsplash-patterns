"""Stage 3: analyze each decomposition (noise comparison, stability, plots, reports).

Run from the project root:

    conda run -n cse422 python scripts/03_analyze.py --method all

Uses src/analysis/ (every report), src/decompose/ (load, and get_fit for the
stability refits), src/matrix.py (load_processed) and src/config.py. The
previous stage is scripts/02_decompose.py.

Reads the processed folder (default data/processed/) and
results/decomposition/<method>.npz. Stops with an error if a decomposition
does not match the processed data (different shape or cleaning settings).

For each method, writes to results/<method>/:
    summary.txt           singular values against the null maximum (above
                          noise or not), sanity checks, effective sizes,
                          popularity correlations (raw and degree-adjusted),
                          subspace and single-vector stability, top titles
    stability.txt         both stability checks in detail
    scree.png             singular values and share of total per component
    patterns.html         top/bottom collections and photos per component
    analysis_config.json  the settings used
Also writes results/comparison.txt (the methods side by side) and
results/null_comparison.png (real singular values against noise, per method).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.gallery import write_gallery  # noqa: E402
from src.analysis.null import null_spectrum, parallel_analysis  # noqa: E402
from src.analysis.popularity import popularity_correlations  # noqa: E402
from src.analysis.scores import degree_adjusted, effective_sizes  # noqa: E402
from src.analysis.spectrum import (  # noqa: E402
    null_comparison_plot,
    popularity_component_info,
    scree_plot,
    spectrum_table,
    svd_reg_info,
    svd_sanity_checks,
    top_titles,
)
from src.analysis.stability import split_half_stability, subspace_stability  # noqa: E402
from src.config import Config, add_config_args, config_from_args, read_json, write_json  # noqa: E402
from src.decompose import get_fit, load  # noqa: E402
from src.matrix import Processed, load_processed  # noqa: E402

SINGLE_VECTOR_LABEL = "single-vector stability (underrates near-equal components)"


def fmt_table(df: pd.DataFrame, floats: str = "{:.6f}") -> str:
    return df.to_string(index=False, float_format=floats.format)


def check_inputs(cfg: Config, data: Processed, method: str, decomp) -> dict:
    """Raise SystemExit if the decomposition does not belong to the processed data."""
    stamp = read_json(cfg.decomposition_dir / f"{method}.json") or {}
    problems = []
    if decomp.U.shape[0] != data.matrix.shape[0] or decomp.Vt.shape[1] != data.matrix.shape[1]:
        problems.append(f"shape {decomp.U.shape[0]} x {decomp.Vt.shape[1]} does not match "
                        f"the processed matrix {data.matrix.shape}")
    if stamp.get("clean_settings") not in (None, data.clean_config["settings"]):
        problems.append(f"it was computed on data cleaned with {stamp['clean_settings']}, "
                        f"but the processed data used {data.clean_config['settings']}")
    if problems:
        sys.exit(f"[{method}] decomposition is out of date: " + "; ".join(problems)
                 + ". Rerun scripts/02_decompose.py.")
    return stamp


def noise_section(pa: pd.DataFrame, pa_summary: dict, spectrum: pd.DataFrame, null) -> list[str]:
    table = spectrum.merge(pa[["component", "null_max", "null_mean", "above_noise"]],
                           on="component")
    repaired = np.mean([s["duplicates_repaired"] for s in null.shuffles])
    comps = [s["components"] for s in null.shuffles]
    n_nontrivial = int((~table["trivial"]).sum())
    return [
        "== Singular values against noise (parallel analysis) ==",
        f"Null: {len(null.shuffles)} shuffled matrices with the same photo counts and "
        f"collection sizes ({repaired:,.0f} duplicates repaired per shuffle on average; "
        f"connected components per shuffle: {sorted(set(comps))}); {null.seconds:.1f}s.",
        "A component is above noise if its singular value exceeds the largest singular "
        "value at the same rank over all shuffles.",
        f"Above noise: {pa_summary['n_above']} of {n_nontrivial} non-trivial components; "
        f"leading components above noise in a row: {pa_summary['n_leading']}",
        "",
        fmt_table(table),
        "",
    ]


def analyze_method(cfg: Config, data: Processed, method: str) -> dict:
    """Run every analysis for one method and write results/<method>/."""
    t_method = time.perf_counter()
    decomp = load(cfg.decomposition_dir / f"{method}.npz")
    stamp = check_inputs(cfg, data, method, decomp)
    fit = get_fit(method, cfg.reg_scale)
    out = cfg.method_dir(method)
    out.mkdir(parents=True, exist_ok=True)
    M = data.matrix
    A = M.A
    photo_counts = M.collections_per_photo()

    spectrum = spectrum_table(decomp)
    scree_plot(decomp, out / "scree.png")
    sanity = svd_sanity_checks(decomp, photo_counts) if method == "svd" else None
    reg_info = svd_reg_info(decomp, photo_counts) if method == "svd-reg" else None
    adjusted = degree_adjusted(decomp, A)
    effective = effective_sizes(decomp, A, cfg.effective_components)
    popularity = popularity_correlations(decomp, photo_counts, cfg.popularity_components,
                                         adjusted)
    titles = top_titles(decomp, M.collection_titles, cfg.title_components, cfg.title_count)

    null = null_spectrum(A, fit, decomp.k, cfg.n_null, cfg.seed)
    pa, pa_summary = parallel_analysis(decomp.s, null, decomp.n_trivial)
    pop_info = (popularity_component_info(decomp, photo_counts, pa)
                if method == "pca" else None)
    print(f"[{method}] null: {cfg.n_null} shuffled matrices in {null.seconds:.1f}s; "
          f"{pa_summary['n_above']} components above noise "
          f"({pa_summary['n_leading']} leading)")

    t0 = time.perf_counter()
    single = split_half_stability(A, fit, decomp.k, seed=cfg.seed, n_splits=cfg.stability_splits,
                                  n_components=cfg.stability_components)
    subspace = subspace_stability(A, fit, cfg.subspace_m, cfg.subspace_splits, cfg.seed)
    print(f"[{method}] stability checks in {time.perf_counter() - t0:.1f}s")

    heading = (f"{M.shape[0]:,} photos x {M.shape[1]:,} collections; cleaning "
               f"{data.clean_config['settings']}; k={decomp.k}")
    write_gallery(decomp, M.collection_titles, data.photos, out / "patterns.html",
                  n_components=cfg.gallery_components, n_photos=cfg.gallery_photos,
                  n_collections=cfg.gallery_collections, heading=heading)

    subspace_lines = [
        "== Subspace stability (principal angles between random halves) ==",
        "Span of the first m non-trivial degree-adjusted photo scores in each half of the "
        "collections; cosines of the principal angles (1 = same subspace).",
        f"mean_cos / mean_cos_sd: mean cosine, averaged / s.d. over {cfg.subspace_splits} "
        "splits; min_cos: smallest cosine, averaged over splits; min_cos_worst: smallest in "
        "any split.",
        fmt_table(subspace.table, "{:.3f}"),
        "",
    ]
    single_lines = [
        f"== {SINGLE_VECTOR_LABEL} ==",
        "Best |cosine| match of each half-1 component among half-2 components (raw photo "
        f"scores; {cfg.stability_splits} splits; 'matches' = best-matching component per split).",
        fmt_table(single.table, "{:.3f}"),
        "",
    ]
    (out / "stability.txt").write_text("\n".join(
        [f"Stability checks: {method}", ""] + subspace_lines
        + ["Per split:", fmt_table(pd.DataFrame(subspace.per_split), "{:.3f}"), ""]
        + single_lines + ["Splits:", *(f"  {i + 1}: {s}" for i, s in enumerate(single.splits))]
    ) + "\n", encoding="utf-8")

    lines = [
        f"Method: {method}   k={decomp.k}   n_trivial={decomp.n_trivial}",
        f"Matrix: {M.shape[0]:,} photos x {M.shape[1]:,} collections, {M.nnz:,} ones",
        f"Cleaning settings: {data.clean_config['settings']}",
        f"Decomposition settings: {stamp.get('settings', 'unknown')}",
        "",
        *noise_section(pa, pa_summary, spectrum, null),
    ]
    if sanity is not None:
        lines += [
            "== SVD sanity checks ==",
            f"Top singular value = {sanity['top_singular_value']:.12f}  "
            f"(|s1 - 1| <= 1e-6: {'PASS' if sanity['top_singular_value_ok'] else 'FAIL'})",
            f"corr(U[:,0], sqrt(photo counts)) = {sanity['u0_sqrt_count_corr']:.6f}  "
            f"(> 0.999: {'PASS' if sanity['u0_sqrt_count_corr_ok'] else 'FAIL'})",
            "",
        ]
    if pop_info is not None:
        lines += [
            "== pca component 1: popularity component (treated as trivial, n_trivial = 1) ==",
            f"corr(U[:,0], photo count) = {pop_info['corr_with_photo_count']:.3f}",
            f"singular value {pop_info['singular_value']:.2f} vs noise maximum at rank 1 "
            f"{pop_info['null_max']:.2f}: "
            f"{'below' if pop_info['below_noise_max'] else 'above'} the noise maximum",
            "In shuffled matrices with the same counts, popularity is the only structure and "
            "forms an even larger first component, so component 1 is a popularity component, "
            "not a theme. 'Leading above noise' is counted from component 2.",
            "",
        ]
    if reg_info is not None:
        lines += [
            "== svd-reg first component (information only) ==",
            f"tau_p = {reg_info['tau_p']:.3f} (photos), tau_c = {reg_info['tau_c']:.3f} "
            "(collections)",
            f"Top singular value = {reg_info['top_singular_value']:.6f}",
            f"corr(U[:,0], sqrt(photo count + tau_p)) = {reg_info['u0_sqrt_count_tau_corr']:.6f}",
            "",
        ]
    lines += [
        "== Effective size of each component (participation ratio of degree-adjusted "
        "scores) ==",
        "eff_photos: effective number of photos (1 = one photo, n = spread evenly over all); "
        "eff_collections: the same for collections.",
        fmt_table(effective, "{:,.1f}"),
        "",
        "== Popularity: Spearman(collections per photo, |score|) ==",
        "raw: U as returned; adjusted: degree-adjusted scores (read this one; raw scores of "
        "normalized methods are scaled by sqrt(photo count)).",
        fmt_table(popularity, "{:.3f}"),
        "",
        *subspace_lines,
        *single_lines,
        f"== Top collection titles per component ({cfg.title_count} largest positive and "
        "negative raw collection scores, lowercased) ==",
    ]
    for _, row in titles.iterrows():
        lines += [f"component {row['component']}:",
                  f"  + {row['positive']}",
                  f"  - {row['negative']}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "analysis_config.json", {
        "settings": cfg.analysis_settings(),
        "decompose_settings": stamp.get("settings"),
        "clean_settings": data.clean_config["settings"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"[{method}] wrote {out}/ in {time.perf_counter() - t_method:.1f}s")
    if sanity is not None and not sanity["passed"]:
        print(f"[{method}] WARNING: SVD sanity checks FAILED: {sanity}")
    return {"decomp": decomp, "pa": pa, "pa_summary": pa_summary, "subspace": subspace.table,
            "popularity": popularity, "effective": effective, "titles": titles,
            "sanity": sanity, "reg_info": reg_info, "null": null}


def _subspace_value(table: pd.DataFrame, m: int) -> str:
    row = table[table["m"] == m]
    if row.empty:
        return "n/a"
    r = row.iloc[0]
    sd = "" if pd.isna(r["mean_cos_sd"]) else f" ± {r['mean_cos_sd']:.3f}"
    return f"{r['mean_cos']:.3f}{sd}"


def write_comparison(results: dict, path: Path, data: Processed, cfg: Config) -> None:
    """results/comparison.txt: one column per method."""
    M = data.matrix
    rows = {}
    for method, r in results.items():
        d = r["decomp"]
        rows[method] = {
            "non-trivial components computed": f"{d.k - d.n_trivial}",
            "components above noise": f"{r['pa_summary']['n_above']}",
            "leading components above noise": f"{r['pa_summary']['n_leading']}",
            "subspace stability, m = 5 (mean cos)": _subspace_value(r["subspace"], 5),
            "subspace stability, m = 10 (mean cos)": _subspace_value(r["subspace"], 10),
            f"median popularity corr, degree-adjusted (first {cfg.popularity_components})":
                f"{r['popularity']['spearman_adjusted'].median():.3f}",
            f"median popularity corr, raw (first {cfg.popularity_components})":
                f"{r['popularity']['spearman_raw'].median():.3f}",
            f"median effective photo count (first {cfg.effective_components})":
                f"{r['effective']['eff_photos'].median():,.0f}",
        }
    table = pd.DataFrame(rows)
    lines = [
        "Comparison of decomposition methods",
        f"Matrix: {M.shape[0]:,} photos x {M.shape[1]:,} collections, {M.nnz:,} ones; "
        f"cleaning {data.clean_config['settings']}",
        f"k = {cfg.k}; noise: {cfg.n_null} shuffled matrices with the same photo counts and "
        f"collection sizes; subspace stability: {cfg.subspace_splits} random halves "
        "(± = s.d. over splits)",
        "Non-trivial components only (svd and svd-reg skip component 1).",
        "",
        table.to_string(),
    ]
    if "svd" in results and results["svd"]["sanity"] is not None:
        s = results["svd"]["sanity"]
        lines += ["", f"svd sanity checks: top singular value {s['top_singular_value']:.12f} "
                  f"({'PASS' if s['top_singular_value_ok'] else 'FAIL'}), "
                  f"corr(U[:,0], sqrt(count)) {s['u0_sqrt_count_corr']:.6f} "
                  f"({'PASS' if s['u0_sqrt_count_corr_ok'] else 'FAIL'})"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config) -> None:
    """Run stage 3 with the given settings."""
    data = load_processed(cfg.processed_dir)
    results = {}
    for method in cfg.methods:
        results[method] = analyze_method(cfg, data, method)
    path = cfg.results_dir / "comparison.txt"
    write_comparison(results, path, data, cfg)
    null_comparison_plot({m: r["pa"] for m, r in results.items()},
                         cfg.results_dir / "null_comparison.png")
    print(f"wrote {path} and {cfg.results_dir / 'null_comparison.png'}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
