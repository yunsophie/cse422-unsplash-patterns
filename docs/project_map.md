# Project map

What each stage asks, which script runs it, what it reads and writes, and which part of the report it supports. All commands run from the project root with `conda run -n cse422 ...` (the two embedding scripts with `conda run -n cse422-embed ...`). The "report section" labels are descriptive: there is no report draft in the repository yet, so rename them to match the report.

**Status:** *core* = part of `scripts/run_pipeline.py` or the report summaries. **EXPLORATORY** = chosen after looking at the data; not planned in advance, run separately, and labeled as exploratory in its own output. *not yet reviewed* = produced by the code but its results have not been read or checked yet.

## Core pipeline (`scripts/run_pipeline.py`)

| # | Stage | Question it answers | Script | Inputs | Outputs | Report section | Status |
|---|---|---|---|---|---|---|---|
| 1 | Clean | Which photos and collections, and what is the photo-by-collection matrix? | `scripts/01_clean.py` | `data/unsplash-lite/` (`collections.tsv*`, `photos.tsv*`) | `data/processed/`: `A.npz`, `photo_ids.txt`, `collections.csv`, `photos.csv`, `clean_config.json` | Data | core |
| 2 | Decompose | What are the main patterns in which photos are saved together? (svd, svd-reg, pca, pca-normalized; k = 30) | `scripts/02_decompose.py` | `data/processed/` | `results/decomposition/<method>.npz`, `<method>.json` | Methods | core |
| 3 | Analyze | Are the components above noise, stable across halves of the data, and more than popularity? What does each look like? | `scripts/03_analyze.py` | `data/processed/`, `results/decomposition/` | `results/<method>/` (`summary.txt`, `stability.txt`, `scree.png`, `patterns.html`, `analysis_config.json`), `results/comparison.txt`, `results/null_comparison.png` | Results: are the patterns real? | core |
| 4 | Feature tests | Which kind of information (popularity, colors, AI text, user text, photographer, location, CLIP) predicts each component? | `scripts/04_features.py` | `data/processed/`, `results/decomposition/`, `data/unsplash-lite/` (photos, keywords, colors), CLIP embeddings | `results/features/` (`r2_<method>.csv`, `r2_heatmap.png`, `summary.txt`, `features_config.json`) | Results: what explains the patterns | core, **not yet reviewed** |
| 5 | CLIP embeddings | Image embedding of every photo (input to stages 4 and 7) | `scripts/05_embed_clip.py` (cse422-embed env; not run by `run_pipeline.py`, which stops and prints this command if the embeddings are missing) | `data/processed/photos.csv`; downloads each image once at 224 px | `data/embeddings/`: `clip_vitb32.npy`, `clip_vitb32_ids.txt`, `failed.txt`, `meta.json`, `images/` | Methods: image features | core |
| 6 | Cluster | How many groups of photos (K), and what are they? | `scripts/06_cluster.py` | `data/processed/`, `results/decomposition/`, `data/unsplash-lite/keywords.tsv*` | `results/clusters/` (`summary.json`, `k_selection*.csv`, `<method>/clusters.csv`, `photo_clusters.csv`, `gallery.html`) | Results: clusters | core |
| 7 | Visual test | Which clusters can be predicted from the image alone? (thresholds fixed in advance) | `scripts/07_visual_test.py` | `results/clusters/`, CLIP embeddings | `results/visual/` (`summary.json`, `robustness.csv`, `<method>/visual_test.csv`, `overall.json`, `confusion.png`) | Results: visual test | core |

`run_pipeline.py` also writes `results/clusters/pipeline_settings.json` and `results/visual/pipeline_settings.json`, which record the settings it used, so it can tell later whether those stages are up to date.

## Report summaries and figures

| Stage | Question it answers | Script | Inputs | Outputs | Report section | Status |
|---|---|---|---|---|---|---|
| Component count | How many components are real at a large k (150)? Describes the data; not used to choose K. | `scripts/report/count_components.py` | `data/processed/` | `results/components_k150.json`, `results/null_comparison_k150.png` | Results: are the patterns real? | core |
| Final summary | One page of the cluster and visual-test results | `scripts/report/final_summary.py` | `results/components_k150.json`, `results/clusters/`, `results/visual/` | `results/final_summary.md` | Results: clusters, visual test | core |
| Figures | Projection scatter plots; the last two come from the era follow-up | `scripts/figures/make_figures.py` | `data/processed/`, `results/decomposition/`, raw photos | `results/figures/` (`projections_popularity.png`, `projections_subject.png`, `projections_svd_tiny.png`; **EXPLORATORY:** `projections_era.png`, `flowers_saved_vs_downloaded.png`) | Figures | core (two figures exploratory) |
| CLIP check | Are same-collection photos more similar in CLIP than random pairs? | `scripts/exploratory/check_embeddings.py` | `data/processed/A.npz`, CLIP embeddings | `results/embeddings_check.txt` | Methods: image features | core check (script kept with the exploratory scripts, which also use it for DINOv2) |

## EXPLORATORY: upload era (run separately, in this order)

| Stage | Question it answers | Script | Inputs | Outputs | Report section | Status |
|---|---|---|---|---|---|---|
| E1. Metadata scan | Which photo metadata correlate with the component scores? (630 correlations; found the upload-date pattern) | `scripts/exploratory/explore_metadata.py` | `data/processed/`, `results/decomposition/`, raw photos, colors, collections | `results/era/metadata_correlations.csv`, `results/era/explore_metadata.txt` | Exploratory: upload era | **EXPLORATORY** |
| E2. Era follow-up | How much of the components and clusters is upload era? Can CLIP predict upload year? | `scripts/exploratory/era_analysis.py` | `data/processed/`, raw photos, `results/decomposition/`, CLIP, `results/clusters/svd-reg/` | `results/era/component_predictability.csv`, `cluster_era.csv`, `era_tests.json`, `summary.md` | Exploratory: upload era | **EXPLORATORY** |
| E3. DINOv2 features | A second image embedding that keeps more visual style than CLIP | `scripts/exploratory/embed_dinov2.py` (cse422-embed env) | cached images in `data/embeddings/images/` | `data/embeddings/dinov2_vits14_{cls,patchmean}.npy`, `dinov2_vits14_ids.txt`, `dinov2_meta.json`, `dinov2_failed.txt` | Exploratory: upload era | **EXPLORATORY** |
| E4. DINOv2 check | Same-collection similarity check for DINOv2, and its correlation with CLIP | `scripts/exploratory/check_embeddings.py --normalize --compare ...` (see README) | DINOv2 and CLIP embeddings | `results/era/dinov2_{cls,patchmean}_similarity_check.txt` | Exploratory: upload era | **EXPLORATORY** |
| E5. Image and file features | Low-level image statistics; file and camera details (camera makes as listed, and merged) | `python -m src.exploratory.image_stats`, `python -m src.exploratory.file_features [--merge-makes]` | cached images; raw photos | `data/embeddings/image_stats.csv`, `file_features.csv`, `file_features_merged.csv` | Exploratory: upload era | **EXPLORATORY** |
| E6. Era feature test | Can any image features see the upload era that some components track? (decision rule fixed before the results) | `scripts/exploratory/era_features.py` | E3 to E5, CLIP, `results/decomposition/{svd-reg,svd}.npz`, raw photos | `results/era/features_r2.csv`, `features_spearman.csv`, `features_labels.csv`, `features_summary.md`, `era_r2.png` | Exploratory: upload era | **EXPLORATORY** |
| E7. Post-hoc follow-up | What does time add beyond image content? Which collections drive the era components? | `scripts/exploratory/era_followup.py` | as E6, plus `results/era/features_r2.csv` | `results/era/followup_*.csv`, and a marked section of `features_summary.md` | Exploratory: upload era | **EXPLORATORY, post hoc** (added after seeing E6's results) |

## Proposed but never run

From the git history and commit messages:

- **Matching clusters across runs and methods with the assignment problem** (README "Future work", added in commit `6045d49`, PR #5): a per-cluster stability score from an optimal matching of clusters between runs. No code exists.
- **Describing each cluster with an L1-penalized (sparse) keyword classifier** (same commit): no code exists.

Nothing else in the history was proposed and left unrun. The feature tests (stage 4) existed in code since PR #9 but were first run on the real data during the reorganization; their results are marked *not yet reviewed*.

## Other files

- `results/logs/`: saved terminal logs of earlier runs (not written by any script, not tracked).
- `tests/reference_results.json` and `tests/test_reference.py`: the key numbers saved before the reorganization, checked against the current `results/` to within 1e-9.
