"""Stage 4: feature tests -- which kind of information explains each pattern?

Run from the project root:

    conda run -n cse422 python scripts/04_features.py --method all

For every method and each of its first non-trivial components (default 15),
ridge regression predicts each photo's degree-adjusted score from one feature
set at a time, and we report the held-out R^2 (5-fold cross-validation).
See src/analysis/features.py for the feature sets and the test.

Reads:
    data/processed/                       the cleaned matrix and photo IDs
    results/decomposition/<method>.npz    the decompositions
    data/unsplash-lite/                   photos, keywords and colors tables
    data/embeddings/clip_vitb32.npy       CLIP embeddings (optional; used if present)

Writes to results/features/:
    r2_<method>.csv        one row per component: R^2 of every feature set,
                           the best set, and the top collection titles
    r2_heatmap.png         R^2 per component and feature set, one panel per method
    summary.txt            the tables, plus mean R^2 per feature set
    features_config.json   the settings used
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

from src.analysis.features import (  # noqa: E402
    FEATURE_KIND,
    build_feature_sets,
    cross_validated_r2,
    n_features,
)
from src.analysis.scores import degree_adjusted  # noqa: E402
from src.analysis.spectrum import top_titles  # noqa: E402
from src.config import Config, add_config_args, config_from_args, read_json, write_json  # noqa: E402
from src.decompose import load  # noqa: E402
from src.matrix import load_processed  # noqa: E402

OUT_FILES = ["summary.txt", "r2_heatmap.png", "features_config.json"]


def feature_dir(cfg: Config) -> Path:
    return cfg.results_dir / "features"


def load_targets(cfg: Config, data, method: str):
    """The method's decomposition and its targets: degree-adjusted photo scores
    of the first non-trivial components (popularity scaling removed)."""
    decomp = load(cfg.decomposition_dir / f"{method}.npz")
    if decomp.U.shape[0] != data.matrix.shape[0]:
        sys.exit(f"[{method}] decomposition does not match the processed data; "
                 "rerun scripts/02_decompose.py")
    comps = decomp.nontrivial(cfg.feature_components)
    return decomp, comps, degree_adjusted(decomp, data.matrix.A)[:, comps]


def r2_tables(cfg: Config, data, feature_sets: dict) -> dict[str, pd.DataFrame]:
    """Held-out R^2 of every feature set, for every method's components.

    All methods' targets are predicted together (one column each), so the
    feature preparation in each fold is done once per feature set.
    """
    loaded = {m: load_targets(cfg, data, m) for m in cfg.methods}
    Y = np.hstack([t[2] for t in loaded.values()])
    bounds = np.cumsum([0] + [len(t[1]) for t in loaded.values()])
    tables = {m: pd.DataFrame({"component": [j + 1 for j in loaded[m][1]]}) for m in cfg.methods}
    for name, X in feature_sets.items():
        t0 = time.perf_counter()
        r2 = cross_validated_r2(X, Y, n_folds=cfg.feature_folds, seed=cfg.seed)
        for i, m in enumerate(cfg.methods):
            tables[m][name] = r2[bounds[i]:bounds[i + 1]]
        print(f"  {name:12s} {n_features(X):6d} features, mean R^2 "
              + ", ".join(f"{m} {tables[m][name].mean():.3f}" for m in cfg.methods)
              + f"  ({time.perf_counter() - t0:.1f}s)")
    single = [c for c in feature_sets if c not in ("all", "popularity")]
    for m, t in tables.items():
        t["best_feature"] = t[single].idxmax(axis=1)
        t["best_kind"] = t["best_feature"].map(FEATURE_KIND)
        titles = top_titles(loaded[m][0], data.matrix.collection_titles, cfg.feature_components, 3)
        tables[m] = t.merge(titles, on="component", how="left")
    return tables


def heatmap(tables: dict[str, pd.DataFrame], feature_names: list[str], path: Path) -> None:
    """R^2 per component (rows) and feature set (columns), one panel per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tables), figsize=(3.2 * len(tables) + 1, 6), squeeze=False)
    for ax, (method, t) in zip(axes[0], tables.items()):
        R = t[feature_names].to_numpy()
        im = ax.imshow(np.clip(R, 0, 1), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(feature_names)), feature_names, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(t)), t["component"], fontsize=8)
        ax.set_title(method, fontsize=10)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if R[i, j] < 0.5 else "black")
    axes[0][0].set_ylabel("component")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, label="held-out R² (clipped to 0-1)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_text(tables: dict[str, pd.DataFrame], feature_sets: dict, cfg: Config, data) -> str:
    names = list(feature_sets)
    lines = [
        "Feature tests: which kind of information predicts each pattern?",
        f"Matrix: {data.matrix.shape[0]:,} photos x {data.matrix.shape[1]:,} collections",
        f"Target: degree-adjusted photo scores of the first {cfg.feature_components} "
        f"non-trivial components. Ridge regression, alpha chosen inside the training folds; "
        f"R^2 on held-out photos ({cfg.feature_folds}-fold cross-validation).",
        "R^2: 1 = predicted perfectly, 0 = no better than the mean, < 0 = worse.",
        "",
        "Feature sets:",
    ]
    for n in names:
        lines.append(f"  {n:12s} {FEATURE_KIND.get(n, ''):11s} {n_features(feature_sets[n]):,} features")
    if "clip" not in feature_sets:
        lines.append("  (clip: no embeddings found; run scripts/05_embed_clip.py to add them)")
    lines += ["", "== Mean R^2 per feature set (over components) =="]
    means = pd.DataFrame({m: t[names].mean() for m, t in tables.items()})
    lines.append(means.to_string(float_format="{:.3f}".format))
    for method, t in tables.items():
        lines += ["", f"== {method} ==",
                  t[["component", *names, "best_feature"]].to_string(
                      index=False, float_format="{:.3f}".format),
                  "", "Top collection titles (+ / -):"]
        for _, r in t.iterrows():
            lines.append(f"  {r['component']:>3}: + {r['positive']}")
            lines.append(f"       - {r['negative']}")
    return "\n".join(lines) + "\n"


def run(cfg: Config) -> None:
    """Run stage 4 with the given settings."""
    out = feature_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    data = load_processed(cfg.processed_dir)
    t0 = time.perf_counter()
    feature_sets = build_feature_sets(data.matrix.A, data.matrix.photo_ids, cfg.raw_dir,
                                      cfg.embeddings_dir)
    print(f"built {len(feature_sets)} feature sets in {time.perf_counter() - t0:.1f}s: "
          + ", ".join(f"{k} ({n_features(v)})" for k, v in feature_sets.items()))

    tables = r2_tables(cfg, data, feature_sets)
    for method, t in tables.items():
        t.to_csv(out / f"r2_{method}.csv", index=False)
    heatmap(tables, list(feature_sets), out / "r2_heatmap.png")
    (out / "summary.txt").write_text(summary_text(tables, feature_sets, cfg, data), encoding="utf-8")
    write_json(out / "features_config.json", {
        "settings": cfg.features_settings(),
        "decompose_settings": cfg.decompose_settings(),
        "clean_settings": cfg.clean_settings(),
        "methods": list(cfg.methods),
        "feature_sets": {k: n_features(v) for k, v in feature_sets.items()},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"wrote {out}/")


def status(cfg: Config) -> str | None:
    """Return why stage 4 must run, or None if it is up to date (used by run_pipeline.py)."""
    out = feature_dir(cfg)
    files = [out / f for f in OUT_FILES] + [out / f"r2_{m}.csv" for m in cfg.methods]
    gone = [str(f) for f in files if not f.exists()]
    if gone:
        return f"missing {', '.join(gone)}"
    stamp = read_json(out / "features_config.json") or {}
    if (stamp.get("settings") != cfg.features_settings()
            or stamp.get("decompose_settings") != cfg.decompose_settings()
            or stamp.get("clean_settings") != cfg.clean_settings()
            or stamp.get("methods") != list(cfg.methods)):
        return "settings changed"
    return None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
