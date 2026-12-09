"""End-to-end test of scripts/run_pipeline.py on a tiny generated dataset.

Writes collections.tsv000, photos.tsv000 and keywords.tsv000 in the Unsplash
Lite format to a temporary folder (including a duplicate, a topic, and titles
with a tab, a line break, "NA" and HTML). Checks that without CLIP embeddings
the pipeline stops before the feature tests and prints the command that makes
them; then writes small fake embeddings, runs the remaining stages, and checks
that every output file is created. Then checks that a second run skips all seven
stages, and that changing --k reruns everything after clean.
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
        "photo_submitted_at": [f"{2016 + i % 5}-0{1 + i % 9}-15 10:00:00" for i in range(len(ids))],
        "photographer_username": [f"user{i % 7}" for i in range(len(ids))],
    }).to_csv(raw_dir / "photos.tsv000", sep="\t", index=False)
    # Keywords (used by the cluster descriptions): one per planted group, plus one shared.
    pd.DataFrame({
        "photo_id": ids * 2,
        "keyword": [f"group{i // 15}" for i in range(len(ids))] + ["photo"] * len(ids),
        "suggested_by_user": "t",
    }).to_csv(raw_dir / "keywords.tsv000", sep="\t", index=False)


def write_fake_embeddings(processed_dir: Path, emb_dir: Path) -> None:
    """Small random 'CLIP' embeddings aligned to photo_ids.txt, with a group signal."""
    ids = (processed_dir / "photo_ids.txt").read_text().splitlines()
    rng = np.random.default_rng(0)
    E = rng.standard_normal((len(ids), 16)).astype(np.float32)
    for row, pid in enumerate(ids):
        E[row, int(pid[1:]) // 15] += 3.0
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "clip_vitb32.npy", E / np.linalg.norm(E, axis=1, keepdims=True))
    (emb_dir / "clip_vitb32_ids.txt").write_text("".join(f"{p}\n" for p in ids))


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
        "--n-null", "2", "--subspace-splits", "2", "--subspace-m", "2", "3",
        "--embeddings-dir", str(tmp_path / "emb"),
        "--cluster-k-candidates", "2", "3", "--cluster-splits", "2", "--cluster-n-init", "2",
        "--coherence-pairs", "50", "--visual-folds", "2", "--visual-bootstrap", "20",
        "--visual-min-collections", "2", *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)


def test_run_pipeline_end_to_end(tmp_path):
    write_raw_dataset(tmp_path / "raw")
    # Without embeddings: stages 1-3 run, then it stops and prints the command to make them.
    stopped = run_pipeline(tmp_path)
    assert stopped.returncode != 0
    assert "CLIP embeddings not found" in stopped.stderr
    assert "conda run -n cse422-embed python scripts/05_embed_clip.py" in stopped.stderr
    assert "Stage: features" not in stopped.stdout

    write_fake_embeddings(tmp_path / "processed", tmp_path / "emb")
    proc = run_pipeline(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("up to date, skipping") == 3  # clean, decompose, analyze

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
    clustered = ("svd-reg", "svd", "pca")
    expected += [results / "clusters" / f for f in
                 ("summary.json", "k_selection.csv", "k_selection_splits.csv",
                  "pipeline_settings.json")]
    expected += [results / "clusters" / m / f for m in clustered
                 for f in ("clusters.csv", "photo_clusters.csv", "gallery.html")]
    expected += [results / "visual" / f for f in
                 ("summary.json", "robustness.csv", "pipeline_settings.json")]
    expected += [results / "visual" / m / f for m in clustered
                 for f in ("visual_test.csv", "confusion.png", "overall.json")]
    expected += [results / "era" / f for f in
                 ("correlations.csv", "collections.csv", "r2.csv", "one_collection.csv",
                  "summary.txt", "pipeline_settings.json")]
    for path in expected:
        assert path.exists(), f"missing {path}"
        assert path.stat().st_size > 0, f"empty {path}"

    # Topic rows were dropped by default; photos.csv is in matrix row order.
    assert "topicA" not in (processed / "collections.csv").read_text()
    photo_ids = (processed / "photo_ids.txt").read_text().splitlines()
    photos = pd.read_csv(processed / "photos.csv", dtype=str, keep_default_na=False)
    assert list(photos["photo_id"]) == photo_ids
    assert "Dropped as duplicate pairs:  1" in stopped.stdout  # clean ran in the first run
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
    assert again.stdout.count("up to date, skipping") == 7

    # Changing a decomposition setting reruns decompose and analyze, not clean.
    changed = run_pipeline(tmp_path, "--k", "4")
    assert changed.returncode == 0, changed.stderr
    assert changed.stdout.count("up to date, skipping") == 1
    assert np.load(results / "decomposition" / "svd.npz")["s"].shape == (4,)
