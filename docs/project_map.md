# Project map

What each stage asks, which script runs it, what it reads and writes, and which part of the report it supports. All commands run from the project root with `conda run -n cse422 ...` (the CLIP embedding script with `conda run -n cse422-embed ...`). The "report section" labels are descriptive: there is no report draft in the repository yet, so rename them to match the report.

**Scope:** PCA (raw and normalized) vs. normalized SVD (and regularized SVD), the noise and stability checks, spectral clustering, the CLIP visual test, the feature tests, and a simplified upload-time analysis. The earlier, fuller analysis (DINOv2 features, image statistics, file and camera features, the metadata scan and the post-hoc era follow-ups) is in the git tag `full-analysis`; its saved outputs, if you have them, were moved to `results/archive/full-analysis/` (not tracked).

**Component numbering:** the pipeline outputs (`results/<method>/`), the feature tests (`results/features/`) and the upload-time stage (`results/era/`) all number components counting the trivial first one, so for svd, svd-reg and pca the first real component is 2; pca-normalized has no trivial component, so its component 1 is real (and matches svd's component 2). (The analyses in the `full-analysis` tag numbered non-trivial components from 1: their "svd c5" is svd 6 here.)

## Core pipeline (`scripts/run_pipeline.py`)

| # | Stage | Question it answers | Script | Inputs | Outputs | Report section | Notes |
|---|---|---|---|---|---|---|---|
| 1 | Clean | Which photos and collections, and what is the photo-by-collection matrix? | `scripts/01_clean.py` | `data/unsplash-lite/` (`collections.tsv*`, `photos.tsv*`) | `data/processed/`: `A.npz`, `photo_ids.txt`, `collections.csv`, `photos.csv`, `clean_config.json` | Data | |
| 2 | Decompose | What are the main patterns in which photos are saved together? (svd, svd-reg, pca, pca-normalized; k = 30) | `scripts/02_decompose.py` | `data/processed/` | `results/decomposition/<method>.npz`, `<method>.json` | Methods | |
| 3 | Analyze | Are the components above noise, stable across halves of the data, and more than popularity? What does each look like? | `scripts/03_analyze.py` | `data/processed/`, `results/decomposition/` | `results/<method>/` (`summary.txt`, `stability.txt`, `scree.png`, `patterns.html`, `analysis_config.json`), `results/comparison.txt`, `results/null_comparison.png` | Results: are the patterns real? | |
| 4 | Feature tests | Which kind of information (popularity, colors, AI text, user text, photographer, location, CLIP) predicts each component? | `scripts/04_features.py` | `data/processed/`, `results/decomposition/`, `data/unsplash-lite/` (photos, keywords, colors), CLIP embeddings | `results/features/` (`r2_<method>.csv`, `r2_heatmap.png`, `summary.txt`, `features_config.json`) | Results: what explains the patterns | Reviewed 2026-12-08. (a) The popularity R² is low partly by construction: the target is the degree-adjusted score (svd and pca-normalized: each photo's score divided by the square root of its collection count; svd-reg: by the square root of count + tau; pca: not adjusted), and the trivial, popularity-driven first component is skipped (svd, svd-reg and pca; pca-normalized has none, because centering removes it). (b) `user_text` may overlap with the collections: it includes keywords that people suggested (photographers 47%, "unknown" users 45%, admins 9%), and those appear in the titles of the photo's own collections far more often than chance (26% vs 6% for a random photo's collections; AI-only keywords 6% vs 3%). The dataset does not record when or why a keyword was suggested. |
| 5 | CLIP embeddings | Image embedding of every photo (input to stages 4, 7 and 8) | `scripts/05_embed_clip.py` (cse422-embed env; not run by `run_pipeline.py`, which stops and prints this command if the embeddings are missing) | `data/processed/photos.csv`; downloads each image once at 224 px | `data/embeddings/`: `clip_vitb32.npy`, `clip_vitb32_ids.txt`, `failed.txt`, `meta.json`, `images/` | Methods: image features | |
| 6 | Cluster | How many groups of photos (K), and what are they? | `scripts/06_cluster.py` | `data/processed/`, `results/decomposition/`, `data/unsplash-lite/keywords.tsv*` | `results/clusters/` (`summary.json`, `k_selection*.csv`, `<method>/clusters.csv`, `photo_clusters.csv`, `gallery.html`) | Results: clusters | |
| 7 | Visual test | Which clusters can be predicted from the image alone? (thresholds fixed in advance) | `scripts/07_visual_test.py` | `results/clusters/`, CLIP embeddings | `results/visual/` (`summary.json`, `robustness.csv`, `<method>/visual_test.csv`, `overall.json`, `confusion.png`) | Results: visual test | |
| 8 | Upload time | Do some components track when photos were uploaded, and does the upload year add anything beyond the image and the photographer? (svd, svd-reg; first 15 non-trivial components) | `scripts/08_era.py` (`src/analysis/era.py`) | `data/processed/`, `results/decomposition/{svd,svd-reg}.npz`, raw photos and collections (upload and save dates, photographer), CLIP embeddings | `results/era/` (`correlations.csv`, `collections.csv`, `r2.csv`, `one_collection.csv`, `summary.txt`) | Results: upload time | (a) Spearman with upload date, 3 strongest per method flagged; (b) top 5 collections per side with size and median save lag; (c) R² of CLIP, + photographer, + upload year, as in the feature tests; (d) the same without the single collection with the most weight. Chosen after an earlier exploratory scan found the upload-date pattern (see `full-analysis`), so read it as descriptive. |

`run_pipeline.py` also writes `pipeline_settings.json` in `results/clusters/`, `results/visual/` and `results/era/`, recording the settings it used, so it can tell later whether those stages are up to date.

## Report summaries and figures

| Stage | Question it answers | Script | Inputs | Outputs | Report section |
|---|---|---|---|---|---|
| Component count | How many components are real at a large k (150)? Describes the data; not used to choose K. | `scripts/report/count_components.py` | `data/processed/` | `results/components_k150.json`, `results/null_comparison_k150.png` | Results: are the patterns real? |
| Final summary | One page of the cluster and visual-test results | `scripts/report/final_summary.py` | `results/components_k150.json`, `results/clusters/`, `results/visual/` | `results/final_summary.md` | Results: clusters, visual test |
| Figures | Projection scatter plots; `projections_era.png` uses the upload-time stage's module | `scripts/figures/make_figures.py` | `data/processed/`, `results/decomposition/`, raw photos (upload dates) | `results/figures/` (`projections_popularity.png`, `projections_subject.png`, `projections_svd_tiny.png`, `projections_era.png`) | Figures |

## Proposed but never run

From the git history and commit messages:

- **Matching clusters across runs and methods with the assignment problem** (README "Future work", added in commit `6045d49`, PR #5): a per-cluster stability score from an optimal matching of clusters between runs. No code exists.
- **Describing each cluster with an L1-penalized (sparse) keyword classifier** (same commit): no code exists.

## Other files

- `results/logs/`: saved terminal logs of earlier runs (not written by any script, not tracked).
- `results/archive/full-analysis/`: outputs of the analyses removed in the scope cleanup (not tracked).
- `tests/reference_results.json` and `tests/test_reference.py`: the key numbers, checked against the current `results/` to within 1e-9.
