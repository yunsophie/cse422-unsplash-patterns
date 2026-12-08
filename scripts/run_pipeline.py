"""Run the whole pipeline: clean -> decompose -> analyze -> features.

Run from the project root:

    conda run -n cse422 python scripts/run_pipeline.py            # skip up-to-date stages
    conda run -n cse422 python scripts/run_pipeline.py --force    # rerun everything

Calls the run(cfg) function of scripts/clean.py, scripts/decompose.py,
scripts/analyze.py and scripts/features.py in that order, with one Config
built from src/config.py.
Accepts the same flags (e.g. --min-photo, --k, --method), plus --force.

A stage is skipped if all of its output files exist and were made with the
current settings (recorded in data/processed/clean_config.json,
results/decomposition/<method>.json, results/<method>/analysis_config.json and
results/features/features_config.json). If a stage reruns, every later stage
reruns too, since its input changed.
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

from src.config import Config, add_config_args, config_from_args, read_json  # noqa: E402
from src.matrix import (  # noqa: E402
    CLEAN_CONFIG_FILE,
    COLL_FILE,
    MATRIX_FILE,
    PHOTO_FILE,
    PHOTO_INFO_FILE,
)

ANALYSIS_FILES = ["scree.png", "patterns.html", "stability.txt", "summary.txt",
                  "analysis_config.json"]


def load_stage(name: str):
    """Import scripts/<name>.py by path (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(f"stage_{name}", ROOT / "scripts" / f"{name}.py")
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


STAGES = [("clean", clean_status), ("decompose", decompose_status), ("analyze", analyze_status),
          ("features", features_status)]


def run(cfg: Config, force: bool = False) -> list[str]:
    """Run the stages in order. Returns the names of the stages that ran."""
    ran = []
    for name, status in STAGES:
        reason = "--force" if force else ("an earlier stage reran" if ran else status(cfg))
        print(f"\n######## Stage: {name} ########")
        if reason is None:
            print("up to date, skipping (use --force to rerun)")
            continue
        print(f"running ({reason})")
        t0 = time.perf_counter()
        load_stage(name).run(cfg)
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
