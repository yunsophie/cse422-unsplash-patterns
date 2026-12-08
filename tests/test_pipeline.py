"""End-to-end test of scripts/run_pipeline.py on a tiny generated dataset.

Writes collections.tsv000 and photos.tsv000 in the Unsplash Lite format to a
temporary folder (including a duplicate, a topic, and titles with a tab, a
line break, "NA" and HTML), runs all four stages, and checks that every
output file is created. Then checks that a second run skips every stage, and
that changing --k reruns only decompose and analyze.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from conftest import planted_matrix

ROOT = Path(__file__).resolve().parents[1]


def write_raw_dataset(raw_dir: Path) -> None:
    """Write collections.tsv000 and photos.tsv000 in the Unsplash Lite format."""
    A, _ = planted_matrix(n_groups=4, photos_per=15, colls_per=8, p_in=0.7, p_out=0.03, seed=1)
    r, c = A.nonzero()
    titles = [f"group title {j}" for j in range(A.shape[1])]
    titles[0] = "tab\there"
    titles[1] = "two\nlines"
    titles[2] = "NA"
    titles[3] = "<script>alert(1)</script>"
    rows = pd.DataFrame({
        "photo_id": [f"p{i:03d}" for i in r],
        "collection_id": [str(1000 + j) for j in c],
        "collection_title": [titles[j] for j in c],
        "photo_collected_at": "2020-01-01 00:00:00.000000",
        "collection_type": "collection",
    })
    extra = pd.DataFrame({  # a duplicate pair and a topic collection
        "photo_id": [rows["photo_id"][0], "p000", "p001"],
        "collection_id": [rows["collection_id"][0], "topicA", "topicA"],
        "collection_title": [rows["collection_title"][0], "Wallpapers", "Wallpapers"],
        "photo_collected_at": "2020-01-01 00:00:00.000000",
        "collection_type": ["collection", "topic", "topic"],
    })
    raw_dir.mkdir(parents=True)
    pd.concat([rows, extra]).to_csv(raw_dir / "collections.tsv000", sep="\t", index=False)
    ids = [f"p{i:03d}" for i in range(A.shape[0])]
    pd.DataFrame({
        "photo_id": ids,
        "photo_url": [f"https://unsplash.com/photos/{p}" for p in ids],
        "photo_image_url": [f"https://images.unsplash.com/photo-{p}" for p in ids],
        "photo_description": "",
        "ai_description": [f"photo {p}" for p in ids],
    }).to_csv(raw_dir / "photos.tsv000", sep="\t", index=False)


def run_pipeline(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
        "--raw-dir", str(tmp_path / "raw"),
        "--processed-dir", str(tmp_path / "processed"),
        "--results-dir", str(tmp_path / "results"),
        "--min-photo", "2", "--min-coll", "2", "--k", "5",
        "--stability-splits", "2", "--stability-components", "3",
        "--gallery-components", "3", "--effective-components", "3",
        "--title-components", "3", "--popularity-components", "3",
        "--n-null", "2", "--subspace-splits", "2", "--subspace-m", "2", "3", *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)


def test_run_pipeline_end_to_end(tmp_path):
    write_raw_dataset(tmp_path / "raw")
    proc = run_pipeline(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    processed = tmp_path / "processed"
    results = tmp_path / "results"
    expected = [processed / f for f in
                ("A.npz", "photo_ids.txt", "collections.csv", "photos.csv", "clean_config.json")]
    methods = ("svd", "svd-reg", "pca", "pca-normalized")
    expected += [results / "decomposition" / f"{m}.{ext}" for m in methods
                 for ext in ("npz", "json")]
    expected += [results / m / f for m in methods for f in
                 ("scree.png", "patterns.html", "stability.txt", "summary.txt",
                  "analysis_config.json")]
    expected += [results / "comparison.txt", results / "null_comparison.png"]
    expected += [results / "features" / f for f in
                 ("summary.txt", "r2_heatmap.png", "features_config.json",
                  *(f"r2_{m}.csv" for m in methods))]
    for path in expected:
        assert path.exists(), f"missing {path}"
        assert path.stat().st_size > 0, f"empty {path}"

    # Topic rows were dropped by default; photos.csv is in matrix row order.
    assert "topicA" not in (processed / "collections.csv").read_text()
    photo_ids = (processed / "photo_ids.txt").read_text().splitlines()
    photos = pd.read_csv(processed / "photos.csv", dtype=str, keep_default_na=False)
    assert list(photos["photo_id"]) == photo_ids
    assert "Dropped as duplicate pairs:  1" in proc.stdout
    html = (results / "svd" / "patterns.html").read_text()
    assert "<script>alert" not in html
    assert "PASS" in (results / "svd" / "summary.txt").read_text()
    summary = (results / "svd-reg" / "summary.txt").read_text()
    for section in ("Singular values against noise", "Subspace stability",
                    "single-vector stability (underrates near-equal components)",
                    "Effective size", "Top collection titles", "information only"):
        assert section in summary, section
    comparison = (results / "comparison.txt").read_text()
    assert all(m in comparison for m in methods)

    # Second run: everything is up to date and skipped.
    again = run_pipeline(tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.stdout.count("up to date, skipping") == 4

    # Changing a decomposition setting reruns decompose and analyze, not clean.
    changed = run_pipeline(tmp_path, "--k", "4")
    assert changed.returncode == 0, changed.stderr
    assert changed.stdout.count("up to date, skipping") == 1
    assert np.load(results / "decomposition" / "svd.npz")["s"].shape == (4,)
