"""Stage 2: decompose the cleaned matrix (svd, svd-reg, pca, pca-normalized).

Run from the project root:

    conda run -n cse422 python scripts/02_decompose.py --method all --k 30

Uses src/matrix.py (load_processed), src/decompose/ (get_fit, save) and
src/config.py (settings). The previous stage is scripts/01_clean.py; the next is
scripts/03_analyze.py.

Reads the processed folder written by scripts/01_clean.py (default
data/processed/). For each method in --method, writes to results/decomposition/:
    <method>.npz    the Decomposition (U, s, Vt, n_trivial, extra values)
    <method>.json   the settings used (k, seed), the cleaning settings of the
                    data it ran on, and the run time
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, add_config_args, config_from_args, write_json  # noqa: E402
from src.decompose import get_fit, save  # noqa: E402
from src.matrix import load_processed  # noqa: E402


def run(cfg: Config) -> None:
    """Run stage 2 with the given settings."""
    data = load_processed(cfg.processed_dir)
    A = data.matrix.A
    print(f"Matrix: {A.shape[0]:,} photos x {A.shape[1]:,} collections, {A.nnz:,} ones")
    print(f"Cleaning settings: {data.clean_config['settings']}")
    print(f"k={cfg.k}, seed={cfg.seed}, methods={', '.join(cfg.methods)}")

    out = cfg.decomposition_dir
    for method in cfg.methods:
        t0 = time.perf_counter()
        decomp = get_fit(method, cfg.reg_scale)(A, cfg.k, cfg.seed)
        seconds = time.perf_counter() - t0
        save(decomp, out / f"{method}.npz")
        write_json(out / f"{method}.json", {
            "method": method,
            "settings": cfg.decompose_settings(),
            "clean_settings": data.clean_config["settings"],
            "shape": list(A.shape),
            "n_trivial": decomp.n_trivial,
            "seconds": round(seconds, 2),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        top = np.array2string(decomp.s[:10], precision=4, max_line_width=120)
        print(f"\n[{method}] {seconds:.1f}s, n_trivial={decomp.n_trivial}")
        print(f"  top 10 singular values: {top}")
        print(f"  saved {out / f'{method}.npz'}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
