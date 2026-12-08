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
conda env create -f environment-embed.yml    # "cse422-embed": CLIP and DINOv2 embeddings
```

Data: download the Unsplash Lite dataset from https://unsplash.com/data and unzip it into `data/unsplash-lite/`. The `data/` and `results/` folders are not tracked in git (Unsplash's terms do not allow redistributing the images).

## Run the core pipeline

```bash
conda run -n cse422 python scripts/run_pipeline.py            # skips stages that are up to date
conda run -n cse422 python scripts/run_pipeline.py --force    # reruns every stage
```

This runs clean → decompose → analyze → feature tests → cluster → visual test. The CLIP embeddings need the other environment, so the first run stops before the feature tests and prints the command that creates them:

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

## Run the exploratory analyses (separately)

These were chosen after looking at the data and are not part of the core pipeline. They read the pipeline's outputs and write to `results/era/`. Run them in this order:

```bash
conda run -n cse422 python scripts/exploratory/explore_metadata.py    # open-ended metadata scan
conda run -n cse422 python scripts/exploratory/era_analysis.py        # first upload-era follow-up
conda run -n cse422 python scripts/exploratory/check_embeddings.py    # CLIP similarity check

# Upload-era feature test: other image features and file details
conda run -n cse422-embed python scripts/exploratory/embed_dinov2.py
conda run -n cse422 python scripts/exploratory/check_embeddings.py \
    --embeddings data/embeddings/dinov2_vits14_cls.npy --ids data/embeddings/dinov2_vits14_ids.txt \
    --normalize --compare data/embeddings/clip_vitb32.npy --out results/era/dinov2_cls_similarity_check.txt
conda run -n cse422 python scripts/exploratory/check_embeddings.py \
    --embeddings data/embeddings/dinov2_vits14_patchmean.npy --ids data/embeddings/dinov2_vits14_ids.txt \
    --normalize --compare data/embeddings/clip_vitb32.npy --out results/era/dinov2_patchmean_similarity_check.txt
conda run -n cse422 python -m src.exploratory.image_stats
conda run -n cse422 python -m src.exploratory.file_features
conda run -n cse422 python -m src.exploratory.file_features --merge-makes
conda run -n cse422 python scripts/exploratory/era_features.py
conda run -n cse422 python scripts/exploratory/era_followup.py        # post hoc, added after the results
```

## Tests

```bash
conda run -n cse422 pytest
```

`tests/test_reference.py` checks that the key results (singular values, stability, clusters, visual test, era R²) match `tests/reference_results.json` to within 1e-9. It reads the current files in `results/`, so rerun the pipeline and the exploratory scripts first; it is skipped when `results/` is absent.

## Methods

- **Decompose** computes k = 30 components with each of four methods:

  | Method | Matrix | Trivial first component |
  |---|---|---|
  | `svd` | normalized: D_p^-1/2 A D_c^-1/2 | yes (popularity) |
  | `svd-reg` | regularized (Qin and Rohe, 2013): (D_p + tau_p I)^-1/2 A (D_c + tau_c I)^-1/2, with tau = mean degree | yes |
  | `pca` | A with its columns centered | yes (popularity: corr 0.94 with photo count) |
  | `pca-normalized` | the normalized matrix with its columns centered | no |

  `pca` vs. `pca-normalized` shows the effect of normalizing, and `svd` vs. `pca-normalized` the effect of centering. `svd-reg` keeps tiny, nearly disconnected groups from taking over top components.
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

See [docs/project_map.md](docs/project_map.md) for the other stages (clean, analyze, cluster, visual test) and the exploratory analyses.

## Code layout

```
src/
  config.py  data.py  matrix.py  utils.py
  decompose/     svd, svd_reg, pca, pca_normalized (+ base: Decomposition, top_svd, save/load)
  analysis/      core: scores, null, spectrum, stability, popularity, gallery,
                 features, cluster, visual
  exploratory/   era, era_predict, era_posthoc, image_stats, file_features
scripts/
  01_clean.py  02_decompose.py  03_analyze.py  04_features.py
  05_embed_clip.py  06_cluster.py  07_visual_test.py  run_pipeline.py
  report/        count_components.py  final_summary.py
  figures/       make_figures.py
  exploratory/   explore_metadata.py  era_analysis.py  era_features.py  era_followup.py
                 embed_dinov2.py  check_embeddings.py
tests/           mirrors src/: test_data.py, test_decompose.py, analysis/, exploratory/, scripts/
docs/            project_map.md
```

Rules that keep the stages independent: only `data.py` reads the raw files, and `matrix.py` owns the formats in `data/processed/`. A method in `decompose/` takes a matrix and returns a `Decomposition`, with no file reading or cleaning. Functions in `analysis/` skip the first `n_trivial` components, so they work for any method.

## Future work

- **Matching clusters across runs and methods** with the assignment problem: pair up clusters from two runs to maximize their overlap. This is a linear program whose optimal solution is integral (a perfect matching), so it can be solved exactly. The matched overlaps give a stability score for each cluster, not just for the whole clustering.
- **Describing each cluster with a few keywords** using an L1-penalized (sparse) classifier that predicts cluster membership from collection titles or keywords. The penalty keeps only a small set of words with nonzero weight.
