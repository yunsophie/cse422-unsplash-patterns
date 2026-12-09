"""Reference test: the key results must reproduce exactly.

Reads the outputs under data/processed/ and results/ (it does not recompute
them) and compares them with tests/reference_results.json, which was saved
before the repository was reorganized. Rerun the pipeline and the report
scripts (see docs/project_map.md), then run this test.

Numbers must match to within TOL (1e-9); counts, labels and the fingerprint
of each method's cluster assignments must match exactly. Values that the
pipeline only saves as rounded text (subspace stability, 3 decimals; the
k = 30 above-noise counts) are compared as saved.

Skipped when the outputs are not there (e.g. a fresh clone without data).

To (re)write the reference, which should only be done on purpose:

    conda run -n cse422 python tests/test_reference.py --write
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
REFERENCE = Path(__file__).with_name("reference_results.json")
TOL = 1e-9

METHODS = ["svd", "svd-reg", "pca", "pca-normalized"]
#: Methods whose subspace stability is in the reference (pca-normalized: not yet).
STABILITY_METHODS = ["svd", "svd-reg", "pca"]
CLUSTER_METHODS = ["svd-reg", "svd", "pca"]


def _num(x):
    """JSON-safe float (NaN -> None)."""
    x = float(x)
    return None if math.isnan(x) else x


def _subspace(summary: str, m: int) -> dict:
    """Subspace-stability row for m from a results/<method>/summary.txt."""
    block = summary.split("== Subspace stability", 1)[1]
    for line in block.splitlines():
        parts = line.split()
        if parts and parts[0] == str(m) and len(parts) >= 5:
            return {"mean_cos": float(parts[1]), "mean_cos_sd": float(parts[2]),
                    "min_cos": float(parts[3]), "min_cos_worst": float(parts[4])}
    raise ValueError(f"no subspace-stability row for m = {m}")


def _above_noise(summary: str) -> list[int]:
    m = re.search(r"Above noise: (\d+) of (\d+) non-trivial components; "
                  r"leading components above noise in a row: (\d+)", summary)
    if m is None:
        raise ValueError("no 'Above noise' line")
    return [int(g) for g in m.groups()]


def _table(df: pd.DataFrame, key_cols: list[str], value_cols: list[str]) -> dict:
    """{"k1|k2": [v1, v2, ...]} for every row."""
    out = {}
    for _, row in df.iterrows():
        out["|".join(str(row[c]) for c in key_cols)] = [_num(row[c]) for c in value_cols]
    return out


def collect() -> dict:
    """The key numbers, read from the current outputs."""
    ref: dict = {}
    cfg = json.loads((PROCESSED / "clean_config.json").read_text())
    import scipy.sparse as sp

    A = sp.load_npz(PROCESSED / "A.npz")
    ref["matrix"] = {"n_photos": int(A.shape[0]), "n_collections": int(A.shape[1]),
                     "nnz": int(A.nnz),
                     # raw_dir is a local absolute path: not part of the result
                     "clean_settings": {k: v for k, v in cfg.get("settings", {}).items()
                                        if k != "raw_dir"}}

    ref["singular_values_top10"] = {}
    for m in METHODS:
        with np.load(RESULTS / "decomposition" / f"{m}.npz", allow_pickle=False) as f:
            ref["singular_values_top10"][m] = [float(v) for v in f["s"][:10]]

    ref["subspace_stability"], ref["above_noise_k30"] = {}, {}
    for m in METHODS:
        summary = (RESULTS / m / "summary.txt").read_text()
        if m in STABILITY_METHODS:
            ref["subspace_stability"][m] = {f"m{k}": _subspace(summary, k) for k in (5, 10)}
        ref["above_noise_k30"][m] = dict(zip(["above", "of", "leading"], _above_noise(summary)))
    k150 = json.loads((RESULTS / "components_k150.json").read_text())
    ref["above_noise_k150"] = {m: {k: v[k] for k in ("above_noise", "leading_above_noise",
                                                     "non_trivial_computed")}
                               for m, v in k150["methods"].items()}

    cs = json.loads((RESULTS / "clusters" / "summary.json").read_text())
    ref["clusters"] = {"K": cs["K"], "stability": cs["stability"], "agreement": cs["agreement"],
                       "k_selection": _table(pd.read_csv(RESULTS / "clusters" / "k_selection.csv"),
                                             ["K"], ["mean_ari", "sd_ari", "min_ari"])}
    ref["cluster_sizes"], ref["cluster_assignment_sha256"] = {}, {}
    for m in CLUSTER_METHODS:
        pc = pd.read_csv(RESULTS / "clusters" / m / "photo_clusters.csv", dtype={"photo_id": str})
        ref["cluster_sizes"][m] = [int(v) for v in pc["cluster"].value_counts().sort_index()]
        text = "\n".join(f"{p}\t{c}" for p, c in zip(pc["photo_id"], pc["cluster"]))
        ref["cluster_assignment_sha256"][m] = hashlib.sha256(text.encode()).hexdigest()

    ref["visual"] = {}
    for m in CLUSTER_METHODS:
        overall = json.loads((RESULTS / "visual" / m / "overall.json").read_text())
        vt = pd.read_csv(RESULTS / "visual" / m / "visual_test.csv")
        ref["visual"][m] = {
            "accuracy": overall["accuracy"], "balanced_accuracy": overall["balanced_accuracy"],
            "balanced_accuracy_shuffled": overall["balanced_accuracy_shuffled"],
            "recall": [float(v) for v in vt["recall"]],
            "recall_lo": [float(v) for v in vt["recall_lo"]],
            "recall_hi": [float(v) for v in vt["recall_hi"]],
            "labels": [str(v) for v in vt["label"]],
        }
    rob = pd.read_csv(RESULTS / "visual" / "robustness.csv")
    ref["visual_robustness"] = rob.astype(str).to_dict(orient="list")

    era = RESULTS / "era"
    corr = pd.read_csv(era / "correlations.csv")
    r2 = pd.read_csv(era / "r2.csv")
    one = pd.read_csv(era / "one_collection.csv", dtype={"collection_id": str})
    coll = pd.read_csv(era / "collections.csv", dtype={"collection_id": str})
    ref["era"] = {
        "spearman": _table(corr, ["method", "component"], ["spearman"]),
        "flagged": {m: [int(c) for c in g.loc[g["flagged"], "component"]]
                    for m, g in corr.groupby("method")},
        "r2": _table(r2, ["method", "component"],
                     ["clip", "clip_photographer", "clip_photographer_year", "gain_year"]),
        "one_collection": _table(one, ["method", "component"],
                                 ["photos_dropped", "spearman", "clip", "clip_photographer",
                                  "clip_photographer_year", "gain_year"]),
        "one_collection_dropped": dict(zip(one["method"] + "|" + one["component"].astype(str),
                                           one["collection_id"])),
        "top_collections": {f"{m}|{c}|{s}": list(g["collection_id"]) for (m, c, s), g in
                            coll.groupby(["method", "component", "side"])},
        "median_save_lag_days": _table(coll, ["method", "component", "side", "rank"],
                                       ["size", "median_save_lag_days"]),
    }

    ref["features_r2"] = {}
    for m in METHODS:
        df = pd.read_csv(RESULTS / "features" / f"r2_{m}.csv")
        num = [c for c in df.select_dtypes("number").columns if c != "component"]
        ref["features_r2"][m] = _table(df, ["component"], num)
        ref["features_r2"][m]["best_feature"] = [str(v) for v in df["best_feature"]]
    return ref


def compare(expected, actual, path="") -> list[str]:
    """Differences between two nested structures (numbers within TOL)."""
    diffs = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k in sorted(set(expected) | set(actual)):
            if k not in actual:
                diffs.append(f"{path}/{k}: missing")
            elif k not in expected:
                diffs.append(f"{path}/{k}: not in reference")
            else:
                diffs += compare(expected[k], actual[k], f"{path}/{k}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        for i, (e, a) in enumerate(zip(expected, actual)):
            diffs += compare(e, a, f"{path}[{i}]")
    elif isinstance(expected, bool) or isinstance(expected, str) or expected is None:
        if expected != actual:
            diffs.append(f"{path}: {actual!r} != {expected!r}")
    elif isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)) or abs(actual - expected) > TOL:
            diffs.append(f"{path}: {actual!r} != {expected!r}")
    elif expected != actual:
        diffs.append(f"{path}: {actual!r} != {expected!r}")
    return diffs


def _outputs_present() -> bool:
    return (PROCESSED / "A.npz").exists() and (RESULTS / "era" / "r2.csv").exists()


@pytest.mark.skipif(not _outputs_present(), reason="results/ or data/processed/ not present")
def test_key_results_match_reference():
    expected = json.loads(REFERENCE.read_text())
    diffs = compare(expected, collect())
    assert not diffs, f"{len(diffs)} values differ from the reference:\n" + "\n".join(diffs[:50])


def test_compare_detects_differences():
    ref = {"a": [1.0, 2.0], "b": {"c": "visual"}, "n": 3}
    assert compare(ref, {"a": [1.0, 2.0 + 1e-12], "b": {"c": "visual"}, "n": 3}) == []
    assert compare(ref, {"a": [1.0, 2.0 + 1e-6], "b": {"c": "visual"}, "n": 3})
    assert compare(ref, {"a": [1.0, 2.0], "b": {"c": "mixed"}, "n": 3})
    assert compare(ref, {"a": [1.0], "b": {"c": "visual"}, "n": 3})


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        REFERENCE.write_text(json.dumps(collect(), indent=1, sort_keys=True) + "\n")
        print(f"wrote {REFERENCE}")
    else:
        sys.exit("usage: python tests/test_reference.py --write")
