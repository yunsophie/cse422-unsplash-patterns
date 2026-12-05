"""Pipeline settings: one Config dataclass that every script uses.

Pipeline role: shared by all three stages and by scripts/run_pipeline.py.
Imports nothing from the project.

Contents
  Config            frozen dataclass of every setting, with defaults:
                    paths (raw_dir, processed_dir, results_dir), cleaning
                    (min_photo, min_coll, keep_topics), decomposition (k, seed,
                    methods), and analysis sizes (fringe_*, popularity_*,
                    stability_*, gallery_*). Also:
                      decomposition_dir, method_dir(method)   output folders
                      clean_settings(), decompose_settings(),
                      analysis_settings()   the settings that determine each
                                            stage's output
  add_config_args   adds a command-line flag for every Config field
  config_from_args  builds a Config from parsed flags; flags not given keep
                    the defaults
  write_json / read_json   helpers for the settings "stamp" files

Stamp files: each stage writes the settings it used (data/processed/
clean_config.json, results/decomposition/<method>.json,
results/<method>/analysis_config.json). scripts/analyze.py uses them to refuse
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

METHOD_CHOICES = ("svd", "pca")


@dataclass(frozen=True)
class Config:
    """Settings for the clean -> decompose -> analyze pipeline."""

    # Paths
    raw_dir: Path = ROOT / "data" / "unsplash-lite"
    processed_dir: Path = ROOT / "data" / "processed"
    results_dir: Path = ROOT / "results"

    # Stage 1: cleaning
    min_photo: int = 5  # keep photos in at least this many collections
    min_coll: int = 5  # keep collections with at least this many photos
    keep_topics: bool = False  # keep Unsplash's editorial "topic" rows

    # Stage 2: decomposition
    k: int = 30  # number of components
    seed: int = 0
    methods: tuple[str, ...] = METHOD_CHOICES

    # Stage 3: analysis
    fringe_components: int = 10  # non-trivial components checked for fringe groups
    fringe_multiplier: float = 3.0  # "large score" means |U[i, j]| > this / sqrt(n_photos)
    popularity_components: int = 5  # non-trivial components checked against popularity
    stability_splits: int = 3  # random split-halves to average over
    stability_components: int = 20  # non-trivial components compared across halves
    gallery_components: int = 20  # non-trivial components shown in patterns.html
    gallery_photos: int = 12  # photos shown per side (high / low) of a component
    gallery_collections: int = 10  # collection titles shown per side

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
        return {"k": self.k, "seed": self.seed}

    def analysis_settings(self) -> dict:
        """Settings that determine the analysis output."""
        names = [
            "fringe_components", "fringe_multiplier", "popularity_components",
            "stability_splits", "stability_components", "gallery_components",
            "gallery_photos", "gallery_collections", "seed",
        ]
        return {n: getattr(self, n) for n in names}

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
    g.add_argument("--min-photo", type=int, help=f"min collections per photo (default {d.min_photo})")
    g.add_argument("--min-coll", type=int, help=f"min photos per collection (default {d.min_coll})")
    g.add_argument("--keep-topics", action="store_true", default=None,
                   help="keep Unsplash topic rows (default: drop them)")
    g.add_argument("--k", type=int, help=f"number of components (default {d.k})")
    g.add_argument("--seed", type=int, help=f"random seed (default {d.seed})")
    g.add_argument("--method", choices=[*METHOD_CHOICES, "all"],
                   help="which decomposition(s) to run (default all)")
    for name in ["fringe_components", "popularity_components", "stability_splits",
                 "stability_components", "gallery_components", "gallery_photos",
                 "gallery_collections"]:
        g.add_argument("--" + name.replace("_", "-"), type=int,
                       help=f"default {getattr(d, name)}")
    g.add_argument("--fringe-multiplier", type=float, help=f"default {d.fringe_multiplier}")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    """Build a Config from parsed flags, keeping defaults for flags not given."""
    overrides = {}
    for f in fields(Config):
        value = getattr(args, f.name, None)
        if value is not None:
            overrides[f.name] = value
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
