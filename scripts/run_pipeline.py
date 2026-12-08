"""Run the core pipeline: clean -> decompose -> analyze -> features -> cluster -> visual test -> era.

Run from the project root:

    conda run -n cse422 python scripts/run_pipeline.py            # skip up-to-date stages
    conda run -n cse422 python scripts/run_pipeline.py --force    # rerun everything

Calls the run(cfg) function of scripts/01_clean.py, 02_decompose.py,
03_analyze.py, 04_features.py, 06_cluster.py, 07_visual_test.py and 08_era.py
in that order, with one Config built from src/config.py. Accepts the same flags
(e.g. --min-photo, --k, --method), plus --force.

The CLIP embeddings (scripts/05_embed_clip.py) run in a separate conda
environment, so they are not a stage here: before the feature tests, the
pipeline checks that they exist and, if not, stops and prints the command
that creates them. Rerun this command afterwards; finished stages are skipped.

A stage is skipped if all of its output files exist and were made with the
current settings (recorded in data/processed/clean_config.json,
results/decomposition/<method>.json, results/<method>/analysis_config.json,
results/features/features_config.json, and the pipeline_settings.json files
this script writes in results/clusters/, results/visual/ and results/era/). If a stage
reruns, every later stage reruns too, since its input changed.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, add_config_args, config_from_args, read_json, write_json  # noqa: E402
from src.matrix import (  # noqa: E402
    CLEAN_CONFIG_FILE,
    COLL_FILE,
    MATRIX_FILE,
    PHOTO_FILE,
    PHOTO_INFO_FILE,
)

ANALYSIS_FILES = ["scree.png", "patterns.html", "stability.txt", "summary.txt",
                  "analysis_config.json"]


#: Stage name -> script file in scripts/.
STAGE_SCRIPTS = {"clean": "01_clean.py", "decompose": "02_decompose.py", "analyze": "03_analyze.py",
                 "features": "04_features.py", "cluster": "06_cluster.py",
                 "visual_test": "07_visual_test.py", "era": "08_era.py"}
CLIP_FILES = ["clip_vitb32.npy", "clip_vitb32_ids.txt"]
EMBED_COMMAND = """\
  conda env create -f environment-embed.yml                   # once
  conda run -n cse422-embed python scripts/05_embed_clip.py   # downloads ~22,700 small images once"""
SETTINGS_STAMP = "pipeline_settings.json"


def load_stage(name: str):
    """Import a stage's script by path (scripts/ is not a package)."""
    path = ROOT / "scripts" / STAGE_SCRIPTS[name]
    spec = importlib.util.spec_from_file_location(f"stage_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing(paths: list[Path]) -> list[str]:
    return [str(p) for p in paths if not p.exists()]


def clean_status(cfg: Config) -> str | None:
    """Return why stage 1 must run, or None if it is up to date."""
    d = Path(cfg.processed_dir)
    gone = missing([d / f for f in (MATRIX_FILE, PHOTO_FILE, COLL_FILE, PHOTO_INFO_FILE,
                                    CLEAN_CONFIG_FILE)])
    if gone:
        return f"missing {', '.join(gone)}"
    stamp = read_json(d / CLEAN_CONFIG_FILE)
    if stamp.get("settings") != cfg.clean_settings():
        return f"settings changed (was {stamp.get('settings')})"
    return None


def decompose_status(cfg: Config) -> str | None:
    """Return why stage 2 must run, or None if it is up to date."""
    d = cfg.decomposition_dir
    for method in cfg.methods:
        gone = missing([d / f"{method}.npz", d / f"{method}.json"])
        if gone:
            return f"missing {', '.join(gone)}"
        stamp = read_json(d / f"{method}.json")
        if (stamp.get("settings") != cfg.decompose_settings()
                or stamp.get("clean_settings") != cfg.clean_settings()):
            return f"{method}: settings changed"
    return None


def analyze_status(cfg: Config) -> str | None:
    """Return why stage 3 must run, or None if it is up to date."""
    files = [cfg.results_dir / "comparison.txt", cfg.results_dir / "null_comparison.png"]
    for method in cfg.methods:
        files += [cfg.method_dir(method) / f for f in ANALYSIS_FILES]
    gone = missing(files)
    if gone:
        return f"missing {', '.join(gone)}"
    for method in cfg.methods:
        stamp = read_json(cfg.method_dir(method) / "analysis_config.json")
        if (stamp.get("settings") != cfg.analysis_settings()
                or stamp.get("decompose_settings") != cfg.decompose_settings()
                or stamp.get("clean_settings") != cfg.clean_settings()):
            return f"{method}: settings changed"
    return None


def features_status(cfg: Config) -> str | None:
    """Return why stage 4 (feature tests) must run, or None if it is up to date."""
    return load_stage("features").status(cfg)


def _settings(cfg: Config, prefixes: tuple[str, ...], extra: tuple[str, ...]) -> dict:
    d = cfg.to_dict()
    return {k: v for k, v in d.items() if k.startswith(prefixes) or k in extra}


def cluster_settings(cfg: Config) -> dict:
    """Settings that determine results/clusters/ (with the stages before it)."""
    s = _settings(cfg, ("cluster_", "coherence_"), ("seed", "reg_scale", "raw_dir"))
    return {**s, "decompose_settings": cfg.decompose_settings(),
            "clean_settings": cfg.clean_settings()}


def visual_settings(cfg: Config) -> dict:
    """Settings that determine results/visual/ (with the stages before it)."""
    s = _settings(cfg, ("visual_",), ("seed",))
    s["embeddings_dir"] = str(Path(cfg.embeddings_dir).resolve())
    return {**s, "cluster_settings": cluster_settings(cfg)}


def era_settings(cfg: Config) -> dict:
    """Settings that determine results/era/ (with the stages before it)."""
    return {"seed": cfg.seed, "feature_folds": cfg.feature_folds, "methods": list(cfg.methods),
            "raw_dir": str(cfg.raw_dir), "keep_topics": cfg.keep_topics,
            "embeddings_dir": str(Path(cfg.embeddings_dir).resolve()),
            "decompose_settings": cfg.decompose_settings(), "clean_settings": cfg.clean_settings()}


def _stamped_status(files: list[Path], stamp: Path, settings: dict) -> str | None:
    gone = missing(files + [stamp])
    if gone:
        return f"missing {', '.join(gone)}"
    if (read_json(stamp) or {}).get("settings") != settings:
        return "settings changed"
    return None


def cluster_status(cfg: Config) -> str | None:
    """Return why the cluster stage must run, or None if it is up to date."""
    d = cfg.clusters_dir
    files = [d / f for f in ("summary.json", "k_selection.csv", "k_selection_splits.csv")]
    files += [d / m / f for m in cfg.cluster_methods
              for f in ("clusters.csv", "photo_clusters.csv", "gallery.html")]
    return _stamped_status(files, d / SETTINGS_STAMP, cluster_settings(cfg))


def visual_status(cfg: Config) -> str | None:
    """Return why the visual-test stage must run, or None if it is up to date."""
    d = cfg.visual_dir
    files = [d / "summary.json", d / "robustness.csv"]
    files += [d / m / f for m in cfg.cluster_methods
              for f in ("visual_test.csv", "confusion.png", "overall.json")]
    return _stamped_status(files, d / SETTINGS_STAMP, visual_settings(cfg))


ERA_FILES = ["correlations.csv", "collections.csv", "r2.csv", "one_collection.csv", "summary.txt"]


def era_status(cfg: Config) -> str | None:
    """Return why the upload-time stage must run, or None if it is up to date."""
    d = cfg.results_dir / "era"
    return _stamped_status([d / f for f in ERA_FILES], d / SETTINGS_STAMP, era_settings(cfg))


STAGES = [("clean", clean_status), ("decompose", decompose_status), ("analyze", analyze_status),
          ("features", features_status), ("cluster", cluster_status),
          ("visual_test", visual_status), ("era", era_status)]
#: Stages that write their settings stamp through run_pipeline.
STAMPS = {"cluster": (lambda c: c.clusters_dir, cluster_settings),
          "visual_test": (lambda c: c.visual_dir, visual_settings),
          "era": (lambda c: c.results_dir / "era", era_settings)}


def check_embeddings(cfg: Config) -> None:
    """Stop with the command to run if the CLIP embeddings are missing."""
    d = Path(cfg.embeddings_dir)
    gone = missing([d / f for f in CLIP_FILES])
    if gone:
        sys.exit(f"\nCLIP embeddings not found: {', '.join(gone)}\n"
                 f"The feature tests and the visual test need them. Create them with:\n"
                 f"{EMBED_COMMAND}\n"
                 f"then rerun this command (finished stages are skipped).")


def run(cfg: Config, force: bool = False) -> list[str]:
    """Run the stages in order. Returns the names of the stages that ran."""
    ran = []
    for name, status in STAGES:
        if name == "features":
            check_embeddings(cfg)
        reason = "--force" if force else ("an earlier stage reran" if ran else status(cfg))
        print(f"\n######## Stage: {name} ########")
        if reason is None:
            print("up to date, skipping (use --force to rerun)")
            continue
        print(f"running ({reason})")
        t0 = time.perf_counter()
        load_stage(name).run(cfg)
        if name in STAMPS:
            out_dir, settings = STAMPS[name]
            write_json(out_dir(cfg) / SETTINGS_STAMP, {"settings": settings(cfg)})
        print(f"stage {name} finished in {time.perf_counter() - t0:.1f}s")
        ran.append(name)
    return ran


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rerun every stage")
    add_config_args(parser)
    args = parser.parse_args(argv)
    run(config_from_args(args), force=args.force)


if __name__ == "__main__":
    main()
