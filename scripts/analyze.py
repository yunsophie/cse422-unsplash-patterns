"""Stage 3 of 3: analyze each decomposition (plots, gallery, reports).

Run from the project root:

    conda run -n cse422 python scripts/analyze.py --method all

Uses src/analysis/ (every report), src/decompose/ (load, and METHODS for the
stability refits), src/matrix.py (load_processed) and src/config.py. The
previous stage is scripts/decompose.py.

Reads the processed folder (default data/processed/) and
results/decomposition/<method>.npz. Stops with an error if a decomposition
does not match the processed data (different shape or cleaning settings).

For each method, writes to results/<method>/:
    scree.png             singular values and share of total per component
    patterns.html         top/bottom collections and photos per component
    stability.txt         split-half stability per component
    summary.txt           singular values, gaps, sanity checks (svd only),
                          fringe counts, popularity correlations, stability
    analysis_config.json  the settings used
Also writes results/comparison.txt with the methods side by side.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.gallery import write_gallery  # noqa: E402
from src.analysis.popularity import popularity_correlations  # noqa: E402
from src.analysis.spectrum import (  # noqa: E402
    fringe_counts,
    scree_plot,
    spectrum_table,
    svd_sanity_checks,
)
from src.analysis.stability import split_half_stability  # noqa: E402
from src.config import Config, add_config_args, config_from_args, read_json, write_json  # noqa: E402
from src.decompose import METHODS, load  # noqa: E402
from src.matrix import Processed, load_processed  # noqa: E402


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
                 + ". Rerun scripts/decompose.py.")
    return stamp


def analyze_method(cfg: Config, data: Processed, method: str) -> dict:
    """Run every analysis for one method and write results/<method>/."""
    decomp = load(cfg.decomposition_dir / f"{method}.npz")
    stamp = check_inputs(cfg, data, method, decomp)
    out = cfg.method_dir(method)
    out.mkdir(parents=True, exist_ok=True)
    M = data.matrix
    photo_counts = M.collections_per_photo()

    spectrum = spectrum_table(decomp)
    scree_plot(decomp, out / "scree.png")
    sanity = svd_sanity_checks(decomp, photo_counts) if method == "svd" else None
    fringe = fringe_counts(decomp, cfg.fringe_components, cfg.fringe_multiplier)
    popularity = popularity_correlations(decomp, photo_counts, cfg.popularity_components)
    stability = split_half_stability(
        M.A, METHODS[method], decomp.k, seed=cfg.seed, n_splits=cfg.stability_splits,
        n_components=cfg.stability_components)
    heading = (f"{M.shape[0]:,} photos x {M.shape[1]:,} collections; cleaning "
               f"{data.clean_config['settings']}; k={decomp.k}")
    write_gallery(decomp, M.collection_titles, data.photos, out / "patterns.html",
                  n_components=cfg.gallery_components, n_photos=cfg.gallery_photos,
                  n_collections=cfg.gallery_collections, heading=heading)

    stab_text = [
        f"Split-half stability ({method}): best |cosine| match of photo scores between "
        "random halves of the collections",
        "(1 = same pattern, ~0 = unrelated; averaged over splits; 'matches' = best-matching",
        " component in the other half, per split)",
        "",
        fmt_table(stability.table, "{:.3f}"),
        "",
        "Splits:",
        *(f"  {i + 1}: {s}" for i, s in enumerate(stability.splits)),
    ]
    (out / "stability.txt").write_text("\n".join(stab_text) + "\n", encoding="utf-8")

    lines = [
        f"Method: {method}   k={decomp.k}   n_trivial={decomp.n_trivial}",
        f"Matrix: {M.shape[0]:,} photos x {M.shape[1]:,} collections, {M.nnz:,} ones",
        f"Cleaning settings: {data.clean_config['settings']}",
        f"Decomposition settings: {stamp.get('settings', 'unknown')}",
        "",
        "== Singular values and gaps ==",
        fmt_table(spectrum),
        "",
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
    lines += [
        f"== Fringe counts: photos with |U[i,j]| > {cfg.fringe_multiplier:g}/sqrt(n) "
        f"= {fringe.attrs['threshold']:.5f} ==",
        fmt_table(fringe, "{:.4f}"),
        "",
        "== Popularity: Spearman(collections per photo, |U[:,j]|) ==",
        fmt_table(popularity, "{:.3f}"),
        "",
        "== Split-half stability ==",
        fmt_table(stability.table, "{:.3f}"),
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "analysis_config.json", {
        "settings": cfg.analysis_settings(),
        "decompose_settings": stamp.get("settings"),
        "clean_settings": data.clean_config["settings"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"[{method}] wrote {out}/: scree.png, patterns.html, stability.txt, summary.txt")
    if sanity is not None and not sanity["passed"]:
        print(f"[{method}] WARNING: SVD sanity checks FAILED: {sanity}")
    return {"decomp": decomp, "spectrum": spectrum, "sanity": sanity, "fringe": fringe,
            "popularity": popularity, "stability": stability.table}


def side_by_side(results: dict, column: str, key: str, n: int | None = None) -> pd.DataFrame:
    """Put one column of each method's table next to each other, by non-trivial rank."""
    cols = {}
    for method, r in results.items():
        t = r[key].head(n) if n else r[key]
        cols[f"{method} comp"] = t["component"].to_numpy()
        cols[f"{method} {column}"] = t[column].to_numpy()
    length = min(len(v) for v in cols.values())
    return pd.DataFrame({k: v[:length] for k, v in cols.items()},
                        index=pd.RangeIndex(1, length + 1, name="rank"))


def write_comparison(results: dict, path: Path, data: Processed, cfg: Config) -> None:
    """results/comparison.txt: the methods' numbers side by side."""
    M = data.matrix
    lines = [
        "Comparison of decomposition methods",
        f"Matrix: {M.shape[0]:,} photos x {M.shape[1]:,} collections, {M.nnz:,} ones; "
        f"cleaning {data.clean_config['settings']}",
        "Methods: " + ", ".join(f"{m} (n_trivial={r['decomp'].n_trivial})"
                                for m, r in results.items()),
        "Rows are ranked among non-trivial components; 'comp' is the component number.",
        "",
        "== Singular values and gaps (all components, including trivial) ==",
    ]
    spec = {}
    for method, r in results.items():
        t = r["spectrum"]
        spec[f"{method} s"] = t["singular_value"].to_numpy()
        spec[f"{method} gap"] = t["gap_to_next"].to_numpy()
        for extra in ("variance explained", "share of ||M||_F^2"):
            if extra in t:
                spec[f"{method} {extra}"] = t[extra].to_numpy()
    length = min(len(v) for v in spec.values())
    lines.append(pd.DataFrame({k: v[:length] for k, v in spec.items()},
                              index=pd.RangeIndex(1, length + 1, name="component"))
                 .to_string(float_format="{:.6f}".format))
    if "svd" in results and results["svd"]["sanity"] is not None:
        s = results["svd"]["sanity"]
        lines += ["", "== SVD sanity checks ==",
                  f"top singular value = {s['top_singular_value']:.12f} "
                  f"({'PASS' if s['top_singular_value_ok'] else 'FAIL'})",
                  f"corr(U[:,0], sqrt(photo counts)) = {s['u0_sqrt_count_corr']:.6f} "
                  f"({'PASS' if s['u0_sqrt_count_corr_ok'] else 'FAIL'})"]
    lines += ["", "== Popularity: Spearman(collections per photo, |score|) ==",
              side_by_side(results, "spearman_rho", "popularity").to_string(
                  float_format="{:.3f}".format)]
    lines += ["", f"== Fringe counts: photos with |U[i,j]| > {cfg.fringe_multiplier:g}/sqrt(n) ==",
              side_by_side(results, "n_large", "fringe").to_string()]
    lines += ["", "== Split-half stability: mean best |cosine| ==",
              side_by_side(results, "mean_best_cos", "stability").to_string(
                  float_format="{:.3f}".format)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config) -> None:
    """Run stage 3 with the given settings."""
    data = load_processed(cfg.processed_dir)
    results = {}
    for method in cfg.methods:
        results[method] = analyze_method(cfg, data, method)
    path = cfg.results_dir / "comparison.txt"
    write_comparison(results, path, data, cfg)
    print(f"wrote {path}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
