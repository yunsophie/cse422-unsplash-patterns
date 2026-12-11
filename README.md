# CSE 422 Final Project: Patterns in Photo Collections

We apply SVD and spectral clustering to the Unsplash Lite dataset to find patterns in which photos people save to the same collections (a public stand-in for Pinterest boards), and then test which of those patterns can be seen in the images themselves.

## Inspiration

Sites like Pinterest and Unsplash let people save images into collections they name themselves: "Ocean", "Kitchen ideas", "Phone wallpapers". Each collection is a small decision by a person about which images belong together. Across millions of users, these decisions carry a lot of information about how people think about images.

The project was inspired by a recent Pinterest paper, PinCLIP: Large-scale Foundational Multimodal Representation at Pinterest (Beal et al., 2026). PinCLIP trains Pinterest's image and text embedding with two objectives:

* Image-text alignment: a pin's image should match its own text. 
* Neighbor alignment: pins that are saved to the same boards should have similar embeddings.

While Pinterest shows that adding neighbor alignment improves the model's recommendation accuracy, we want to investigate the isolated impact of this objective. To do this, we study the board signal it learns from on its own and measure what that signal captures that the image does not.

**Map of the project:** [docs/project_map.md](docs/project_map.md) lists every stage: the question it answers, its script, inputs and outputs, and which part of the report it supports.

## Setup

Two conda environments: the main one for everything except image embeddings, and a separate one with PyTorch for the embeddings.

```bash
conda env create -f environment.yml          # "cse422": analysis
conda env create -f environment-embed.yml    # "cse422-embed": CLIP embeddings
```

Data: download the Unsplash Lite dataset from https://unsplash.com/data and unzip it into `data/unsplash-lite/`. The `data/` and `results/` folders are not tracked in git (Unsplash's terms do not allow redistributing the images).

## Run the core pipeline

```bash
conda run -n cse422 python scripts/run_pipeline.py            # skips stages that are up to date
conda run -n cse422 python scripts/run_pipeline.py --force    # reruns every stage
```

This runs clean → decompose → analyze → feature tests → cluster → visual test → upload time. The CLIP embeddings need the other environment, so the first run stops before the feature tests and prints the command that creates them:

```bash
conda run -n cse422-embed python scripts/05_embed_clip.py     # downloads ~22,700 small images once
```

Then run `run_pipeline.py` again; finished stages are skipped. Every setting lives in `src/config.py` and can be overridden with a flag (for example `--k 50` or `--method svd`); see `--help`.

Report summaries (after the pipeline):

```bash
conda run -n cse422 python scripts/report/count_components.py   # how many components are real (k = 150)
conda run -n cse422 python scripts/report/final_summary.py      # results/final_summary.md
conda run -n cse422 python scripts/figures/make_figures.py      # results/figures/
```

Extra figures (after the pipeline):

```bash
conda run -n cse422 python scripts/visualize.py                 # results/viz/ (method scatter, t-SNE map, ...)
conda run -n cse422 python scripts/plot_feature_bars.py         # results/features/r2_bars_*.png (slide chart)
conda run -n cse422 python scripts/plot_feature_bars_time.py    # results/features/r2_bars_time_*.png (slide chart, adds upload year)
```

## Where each figure and table in the report comes from

Run the pipeline and the commands above first. Each figure and table in the report is read from these files:

| In the report | File | Command |
|---|---|---|
| Figure 1: singular values vs. shuffled matrices | `results/null_comparison.png` | `run_pipeline.py` (stage 3, analyze) |
| Figure 2: photos on the first two components of each method | `results/viz/2_methods.png` | `scripts/visualize.py` |
| Table 1: comparison of the four methods | `results/comparison.txt` (R² row: `results/features/summary.txt`) | `run_pipeline.py` (stages 3 and 4) |
| Table 2: the first ten pca-normalized components | `results/pca-normalized/summary.txt`, `results/pca-normalized/stability.txt`, `results/features/r2_pca-normalized.csv` | `run_pipeline.py` (stages 3 and 4) |
| Table 3: mean held-out R² per feature set | `results/features/summary.txt` | `run_pipeline.py` (stage 4, feature tests) |
| Table 4: the six clusters and the visual test | `results/final_summary.md` | `run_pipeline.py` (stages 6 and 7), then `scripts/report/final_summary.py` |
| Upload-time results | `results/era/summary.txt` | `run_pipeline.py` (stage 8) |
| All 149 components above noise at k = 150 | `results/components_k150.json` | `scripts/report/count_components.py` |
| Cleaning numbers (photos, collections, saves) | `data/processed/clean_config.json` and the stage 1 printout | `run_pipeline.py` (stage 1, clean) |

## Tests

```bash
conda run -n cse422 pytest
```

`tests/test_reference.py` checks that the key results (singular values, stability, clusters, visual test, feature tests, upload time) match `tests/reference_results.json` to within 1e-9. It reads the current files in `results/`, so rerun the pipeline and the report scripts first; it is skipped when `results/` is absent.

## Methods

- **Decompose** computes k = 30 components with each of four methods:

  | Method | Matrix | Trivial first component |
  |---|---|---|
  | `svd` | normalized: D_p^-1/2 A D_c^-1/2 | yes (popularity) |
  | `svd-reg` | regularized (Qin and Rohe, 2013): (D_p + tau_p I)^-1/2 A (D_c + tau_c I)^-1/2, with tau = mean degree | yes |
  | `pca` | A with its columns centered | yes (popularity: corr 0.94 with photo count) |
  | `pca-normalized` | the normalized matrix D_p^-1/2 A D_c^-1/2 with its columns centered | no (centering removes the popularity component) |

  `pca` vs. `svd` compares PCA of the raw matrix with the normalized SVD that spectral clustering uses; `pca` vs. `pca-normalized` isolates the effect of normalizing, and `pca-normalized` vs. `svd` the effect of centering (centering removes svd's trivial popularity component, so pca-normalized component k matches svd component k+1). `svd-reg` keeps tiny, nearly disconnected groups from taking over top components.
- **Features** tests which kind of information explains each component. For the first 15 non-trivial components of every method, ridge regression predicts each photo's degree-adjusted score from one feature set at a time, and reports R² on held-out photos (5-fold cross-validation; the ridge penalty is chosen inside the training folds):

  | Feature set | Kind | What it is |
  |---|---|---|
  | `popularity` | control | log number of collections, views, downloads |
  | `ai_text` | visual | AI-written description + AI-tagged keywords (made from the pixels) |
  | `colors` | visual | dominant colors (mean RGB, coverage of each named color) |
  | `clip` | visual | CLIP image embeddings, used if `scripts/05_embed_clip.py` has been run |
  | `user_text` | human text | photographer's description + keywords people suggested |
  | `photographer` | other | who took the photo (one-hot) |
  | `location` | other | country and city (one-hot) |
  | `all` | combined | every set above together |

  Wide sparse sets (words, photographers, places) are shrunk to 300 directions with truncated SVD fitted on the training folds only.

- **Upload time** (`scripts/08_era.py`, `src/analysis/era.py`) asks whether some components track when photos were uploaded. For svd and svd-reg (first 15 non-trivial components): (a) the Spearman correlation of each component's scores with the upload date, flagging the 3 strongest per method; (b) for each flagged component, its top 5 collections on each side with size and median save lag (days from upload to save); (c) cross-validated R² of CLIP, CLIP + photographer, and CLIP + photographer + upload year, with the same folds and reductions as the feature tests, and the gain from upload year; (d) the same after dropping the photos of the single collection with the most weight on the component. Results: `results/era/summary.txt`.

**Component numbering:** the pipeline outputs, the feature tests and the upload-time stage number components counting the trivial first one: for svd, svd-reg and pca the first real component is 2, while pca-normalized has no trivial component, so its component 1 is real (and matches svd's component 2).

See [docs/project_map.md](docs/project_map.md) for every stage (clean, analyze, cluster, visual test, ...) with its inputs and outputs.

## Code layout

```
src/
  config.py  data.py  matrix.py  utils.py
  decompose/     svd, svd_reg, pca, pca_normalized (+ base: Decomposition, top_svd, save/load)
  analysis/      scores, null, spectrum, stability, popularity, gallery,
                 features, cluster, visual, era
scripts/
  01_clean.py  02_decompose.py  03_analyze.py  04_features.py
  05_embed_clip.py  06_cluster.py  07_visual_test.py  08_era.py  run_pipeline.py
  visualize.py  plot_feature_bars.py  plot_feature_bars_time.py
  report/        count_components.py  final_summary.py
  figures/       make_figures.py
tests/           mirrors src/: test_data.py, test_decompose.py, analysis/, scripts/
docs/            project_map.md
```

Rules that keep the stages independent: only `data.py` reads the raw files, and `matrix.py` owns the formats in `data/processed/`. A method in `decompose/` takes a matrix and returns a `Decomposition`, with no file reading or cleaning. Functions in `analysis/` skip the first `n_trivial` components, so they work for any method.

## Future work

- **Matching clusters across runs and methods** with the assignment problem: pair up clusters from two runs to maximize their overlap. This is a linear program whose optimal solution is integral (a perfect matching), so it can be solved exactly. The matched overlaps give a stability score for each cluster, not just for the whole clustering.
- **Describing each cluster with a few keywords** using an L1-penalized (sparse) classifier that predicts cluster membership from collection titles or keywords. The penalty keeps only a small set of words with nonzero weight.
- **The earlier, fuller timing analysis** (DINOv2 features, low-level image statistics, file and camera features, post-hoc follow-ups) is in the git tag `full-analysis`.
