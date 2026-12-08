"""Pipeline settings: one Config dataclass that every script uses.

Pipeline role: shared by every stage, the later scripts and
scripts/run_pipeline.py. Imports nothing from the project.

Contents
  Config            frozen dataclass of every setting, with defaults:
                    paths (raw_dir, processed_dir, results_dir,
                    embeddings_dir), cleaning (min_photo, min_coll,
                    keep_topics), decomposition (k, seed, methods, reg_scale),
                    analysis (n_null, effective_*, title_*, popularity_*,
                    stability_*, subspace_*, gallery_*), feature tests
                    (feature_*), clustering (cluster_*, coherence_*) and the
                    visual test (visual_*). Also:
                      decomposition_dir, method_dir(method), clusters_dir,
                      visual_dir            output folders
                      clean_settings(), decompose_settings(),
                      analysis_settings(), features_settings()   the settings
                                            that determine each stage's output
  add_config_args   adds a command-line flag for every Config field
  config_from_args  builds a Config from parsed flags; flags not given keep
                    the defaults
  write_json / read_json   helpers for the settings "stamp" files

Stamp files: each stage writes the settings it used (data/processed/
clean_config.json, results/decomposition/<method>.json,
results/<method>/analysis_config.json, results/features/features_config.json). scripts/03_analyze.py uses them to refuse
a decomposition made from different data, and scripts/run_pipeline.py uses
them to decide which stages to skip.

Example::

    parser = argparse.ArgumentParser()
    add_config_args(parser)
    cfg = config_from_args(parser.parse_args())
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METHOD_CHOICES = ("svd", "svd-reg", "pca", "pca-normalized")


@dataclass(frozen=True)
class Config:
    """Settings for the clean -> decompose -> analyze pipeline."""

    # Paths
    raw_dir: Path = ROOT / "data" / "unsplash-lite"
    processed_dir: Path = ROOT / "data" / "processed"
    results_dir: Path = ROOT / "results"
    embeddings_dir: Path = ROOT / "data" / "embeddings"  # CLIP output of scripts/05_embed_clip.py

    # Stage 1: cleaning
    min_photo: int = 5  # keep photos in at least this many collections
    min_coll: int = 5  # keep collections with at least this many photos
    keep_topics: bool = False  # keep Unsplash's editorial "topic" rows

    # Stage 2: decomposition
    k: int = 30  # number of components
    seed: int = 0
    methods: tuple[str, ...] = METHOD_CHOICES
    reg_scale: float = 1.0  # svd-reg: tau = reg_scale * mean degree

    # Stage 3: analysis
    n_null: int = 10  # shuffled matrices for the comparison against noise
    effective_components: int = 10  # non-trivial components: effective sizes
    title_components: int = 10  # non-trivial components: top collection titles
    title_count: int = 5  # titles listed per sign (positive / negative)
    popularity_components: int = 5  # non-trivial components checked against popularity
    stability_splits: int = 3  # single-vector stability: random split-halves
    stability_components: int = 20  # single-vector stability: components compared
    subspace_splits: int = 5  # subspace stability: random split-halves
    subspace_m: tuple[int, ...] = (2, 5, 10, 20)  # subspace stability: dimensions
    gallery_components: int = 20  # non-trivial components shown in patterns.html
    gallery_photos: int = 12  # photos shown per side (high / low) of a component
    gallery_collections: int = 10  # collection titles shown per side

    # Stage 4: feature tests
    feature_components: int = 15  # non-trivial components predicted from features
    feature_folds: int = 5  # cross-validation folds (held-out R^2)

    # Clustering (scripts/06_cluster.py)
    cluster_methods: tuple[str, ...] = ("svd-reg", "svd", "pca")
    cluster_k_candidates: tuple[int, ...] = (6, 8, 10, 12, 15, 20)
    cluster_k_method: str = "svd-reg"  # the method K is chosen with
    cluster_k_tol: float = 0.02  # within this of the best stability -> smaller K
    cluster_splits: int = 5  # random split-halves for cluster stability (ARI)
    cluster_n_init: int = 20  # k-means restarts
    cluster_top_words: int = 10
    cluster_top_collections: int = 5
    cluster_gallery_photos: int = 20
    coherence_pairs: int = 2000  # random photo pairs per cluster (keyword Jaccard)
    coherence_baseline_groups: int = 5  # random groups for the Jaccard baseline

    # Visual test (scripts/07_visual_test.py); the label thresholds are fixed
    # constants in src/analysis/visual.py, not settings.
    visual_folds: int = 5
    visual_bootstrap: int = 1000
    visual_min_collections: int = 10  # robustness check: photos in >= this many

    @property
    def decomposition_dir(self) -> Path:
        return self.results_dir / "decomposition"

    def method_dir(self, method: str) -> Path:
        """Folder for one method's analysis output, e.g. results/svd/."""
        return self.results_dir / method

    def clean_settings(self) -> dict:
        """Settings that determine the cleaned matrix."""
        return {
            "raw_dir": str(Path(self.raw_dir).resolve()),
            "min_photo": self.min_photo,
            "min_coll": self.min_coll,
            "keep_topics": self.keep_topics,
        }

    def decompose_settings(self) -> dict:
        """Settings that determine one method's decomposition."""
        return {"k": self.k, "seed": self.seed, "reg_scale": self.reg_scale}

    def analysis_settings(self) -> dict:
        """Settings that determine the analysis output."""
        names = [
            "n_null", "effective_components", "title_components", "title_count",
            "popularity_components", "stability_splits", "stability_components",
            "subspace_splits", "gallery_components", "gallery_photos",
            "gallery_collections", "seed",
        ]
        settings = {n: getattr(self, n) for n in names}
        settings["subspace_m"] = list(self.subspace_m)  # a list, as in the JSON stamp
        return settings

    def features_settings(self) -> dict:
        """Settings that determine the feature-test output."""
        return {"feature_components": self.feature_components,
                "feature_folds": self.feature_folds, "seed": self.seed,
                "embeddings_dir": str(Path(self.embeddings_dir).resolve())}

    @property
    def clusters_dir(self) -> Path:
        return self.results_dir / "clusters"

    @property
    def visual_dir(self) -> Path:
        return self.results_dir / "visual"

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
                for k, v in d.items()}


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add a flag for every Config field. Unset flags keep the Config default."""
    d = Config()
    g = parser.add_argument_group("pipeline settings (defaults from src/config.py)")
    g.add_argument("--raw-dir", type=Path, help=f"raw Unsplash files (default {d.raw_dir})")
    g.add_argument("--processed-dir", type=Path, help=f"cleaned matrix (default {d.processed_dir})")
    g.add_argument("--results-dir", type=Path, help=f"results (default {d.results_dir})")
    g.add_argument("--embeddings-dir", type=Path,
                   help=f"CLIP embeddings from scripts/05_embed_clip.py (default {d.embeddings_dir})")
    g.add_argument("--min-photo", type=int, help=f"min collections per photo (default {d.min_photo})")
    g.add_argument("--min-coll", type=int, help=f"min photos per collection (default {d.min_coll})")
    g.add_argument("--keep-topics", action="store_true", default=None,
                   help="keep Unsplash topic rows (default: drop them)")
    g.add_argument("--k", type=int, help=f"number of components (default {d.k})")
    g.add_argument("--seed", type=int, help=f"random seed (default {d.seed})")
    g.add_argument("--method", choices=[*METHOD_CHOICES, "all"],
                   help="which decomposition(s) to run (default all)")
    g.add_argument("--reg-scale", type=float,
                   help=f"svd-reg: tau = reg_scale * mean degree (default {d.reg_scale})")
    g.add_argument("--n-null", type=int,
                   help=f"shuffled matrices for the noise comparison (default {d.n_null})")
    g.add_argument("--subspace-m", type=int, nargs="+",
                   help=f"subspace stability dimensions (default {' '.join(map(str, d.subspace_m))})")
    g.add_argument("--cluster-methods", nargs="+", help=f"default {' '.join(d.cluster_methods)}")
    g.add_argument("--cluster-k-candidates", type=int, nargs="+",
                   help=f"default {' '.join(map(str, d.cluster_k_candidates))}")
    for name in ["cluster_splits", "cluster_n_init", "coherence_pairs", "visual_folds",
                 "visual_bootstrap", "visual_min_collections"]:
        g.add_argument("--" + name.replace("_", "-"), type=int,
                       help=f"default {getattr(d, name)}")
    for name in ["effective_components", "title_components", "title_count",
                 "popularity_components", "stability_splits", "stability_components",
                 "subspace_splits", "gallery_components", "gallery_photos",
                 "gallery_collections", "feature_components", "feature_folds"]:
        g.add_argument("--" + name.replace("_", "-"), type=int,
                       help=f"default {getattr(d, name)}")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    """Build a Config from parsed flags, keeping defaults for flags not given."""
    overrides = {}
    for f in fields(Config):
        value = getattr(args, f.name, None)
        if value is not None:
            overrides[f.name] = tuple(value) if isinstance(value, list) else value
    method = getattr(args, "method", None)
    if method is not None:
        overrides["methods"] = METHOD_CHOICES if method == "all" else (method,)
    return replace(Config(), **overrides)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict | None:
    """Return the parsed JSON file, or None if it does not exist."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
