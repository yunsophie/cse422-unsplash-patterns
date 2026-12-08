# CSE 422 Final Project: Patterns in Photo Collections
We apply SVD and spectral clustering to the Unsplash Lite dataset to find patterns in which photos people save to the same collections, and then test which of those patterns can be seen in the images themselves.

## Inspiration

Sites like Pinterest and Unsplash let people save images into collections they name themselves: "Ocean", "Kitchen ideas", "Phone wallpapers". Each collection is a small decision by a person about which images belong together. Across millions of users, these decisions carry a lot of information about how people think about images.

The project was inspired by a recent Pinterest paper, PinCLIP: Large-scale Foundational Multimodal Representation at Pinterest (Beal et al., 2026). PinCLIP trains Pinterest's image and text embedding with two objectives:

* Image-text alignment: a pin's image should match its own text. 
* Neighbor alignment: pins that are saved to the same boards should have similar embeddings.

While Pinterest shows that adding neighbor alignment improves the model's recommendation accuracy, we want to investigate the isolated impact of this objective. To do this, we study the board signal it learns from on its own and measure what that signal captures that the image does not.

## Setup

Create the conda environment (once):

```bash
conda env create -f environment.yml
```

Activate it (each time you open a new terminal):

```bash
conda activate cse422
```

## Data

The `data/` and `results/` folders are not tracked in git. Download the Unsplash Lite dataset from https://unsplash.com/data and unzip it into `data/unsplash-lite/`.

## Pipeline

The data is cleaned once, and the same saved matrix feeds every decomposition method. Each stage reads the previous stage's output:

| Stage | Script | Reads | Writes |
|---|---|---|---|
| 1. Clean | `scripts/clean.py` | `data/unsplash-lite/` (`collections.tsv*`, `photos.tsv*`) | `data/processed/`: `A.npz`, `photo_ids.txt`, `collections.csv`, `photos.csv`, `clean_config.json` |
| 2. Decompose | `scripts/decompose.py` | `data/processed/` | `results/decomposition/<method>.npz` and `<method>.json` |
| 3. Analyze | `scripts/analyze.py` | `data/processed/`, `results/decomposition/` | `results/<method>/`: `scree.png`, `patterns.html`, `stability.txt`, `summary.txt`; and `results/comparison.txt`, `results/null_comparison.png` |
| 4. Features | `scripts/features.py` | `data/processed/`, `results/decomposition/`, `data/unsplash-lite/` (`photos`, `keywords`, `colors`), `data/embeddings/` (optional) | `results/features/`: `r2_<method>.csv`, `r2_heatmap.png`, `summary.txt`, `features_config.json` |

- **Clean** drops missing IDs, duplicate pairs and Unsplash's editorial topic rows. It keeps photos in at least 5 collections and collections with at least 5 photos, then keeps the largest connected component.
- **Decompose** computes k = 30 components with each of four methods:

  | Method | Matrix | Trivial first component |
  |---|---|---|
  | `svd` | normalized: D_p^-1/2 A D_c^-1/2 | yes (popularity) |
  | `svd-reg` | regularized (Qin and Rohe, 2013): (D_p + tau_p I)^-1/2 A (D_c + tau_c I)^-1/2, with tau = mean degree | yes |
  | `pca` | A with its columns centered | yes (popularity: corr 0.94 with photo count) |
  | `pca-normalized` | the normalized matrix with its columns centered | no |

  `pca` vs. `pca-normalized` shows the effect of normalizing, and `svd` vs. `pca-normalized` the effect of centering. `svd-reg` keeps tiny, nearly disconnected groups from taking over top components.
- **Analyze** checks which components are real and what they mean:
  - **Noise comparison:** singular values against shuffled matrices with the same photo counts and collection sizes.
  - **Stability:** subspace stability, plus the older single-vector check.
  - **Scores:** effective numbers of photos and collections, and popularity correlations on raw and degree-adjusted scores.
  - **Reading the components:** top collection titles and a photo gallery for each component.

- **Features** tests which kind of information explains each component. For the first 15 non-trivial components of every method, ridge regression predicts each photo's degree-adjusted score from one feature set at a time, and reports R² on held-out photos (5-fold cross-validation; the ridge penalty is chosen inside the training folds):

  | Feature set | Kind | What it is |
  |---|---|---|
  | `popularity` | control | log number of collections, views, downloads |
  | `ai_text` | visual | AI-written description + AI-tagged keywords (made from the pixels) |
  | `colors` | visual | dominant colors (mean RGB, coverage of each named color) |
  | `clip` | visual | CLIP image embeddings, used if `scripts/embed.py` has been run |
  | `user_text` | human text | photographer's description + keywords people suggested |
  | `photographer` | other | who took the photo (one-hot) |
  | `location` | other | country and city (one-hot) |
  | `all` | combined | every set above together |

  Wide sparse sets (words, photographers, places) are shrunk to 300 directions with truncated SVD fitted on the training folds only.

Run everything (stages whose outputs are already up to date are skipped):

```bash
conda run -n cse422 python scripts/run_pipeline.py          # add --force to rerun every stage
```

All settings live in `src/config.py`, and every script accepts flags to override them, for example `--min-photo 10 --min-coll 10`, `--k 50`, `--method svd` or `--keep-topics`. Run the tests with `conda run -n cse422 pytest`.

## Code layout

```
src/
  config.py            all settings (one Config dataclass) and the command-line flags for them
  data.py              stage 1: read the raw TSV files, drop missing IDs/duplicates/topics, filter_pairs
  matrix.py            stage 1: build the sparse 0/1 matrix, keep the largest connected component,
                       save and load everything in data/processed/
  decompose/           stage 2: every method has fit(A, k, seed) -> Decomposition
    base.py              Decomposition dataclass, shared truncated-SVD helper (top_svd), save/load
    svd.py               "svd": normalized matrix D_p^-1/2 A D_c^-1/2
    svd_reg.py           "svd-reg": regularized normalized matrix (Qin and Rohe, 2013)
    pca.py               "pca": A with columns centered, via a LinearOperator (never dense)
    pca_normalized.py    "pca-normalized": the normalized matrix with columns centered
    __init__.py          METHODS and get_fit
  analysis/            functions take a Decomposition or arrays and work for any method
    scores.py            stage 3: degree-adjusted scores, effective sizes
    null.py              stage 3: comparison against shuffled matrices
    spectrum.py          stage 3: singular values, gaps, plots, sanity checks, top titles
    popularity.py        stage 3: how much each component tracks photo popularity
    stability.py         stage 3: subspace and single-vector stability
    gallery.py           stage 3: patterns.html
    features.py          stage 4: feature tests
    cluster.py, visual.py           clusters and the visual test
    era.py, era_predict.py, era_posthoc.py, image_stats.py, file_features.py
                                    exploratory upload-era analyses
scripts/
  clean.py             stage 1   data/unsplash-lite/    -> data/processed/
  decompose.py         stage 2   data/processed/        -> results/decomposition/
  analyze.py           stage 3   results/decomposition/ -> results/<method>/, results/comparison.txt
  features.py          stage 4   -> results/features/
  run_pipeline.py      runs the stages, skipping up-to-date ones (--force reruns all)
  embed.py, embed_dinov2.py, check_embeddings.py     image embeddings (separate environment)
  count_components.py, cluster.py, visual_test.py, final_summary.py, make_figures.py
  explore_metadata.py, era_analysis.py, era_features.py, era_followup.py   exploratory era work
tests/                 one test file per area; run with `conda run -n cse422 pytest`
```

Rules that keep the stages independent:
- Only `data.py` reads the raw files. `matrix.py` owns the file formats in `data/processed/`.
- A method in `decompose/` takes a matrix and returns a `Decomposition`, with no file reading or cleaning. To add a method, add a file with a `fit` function and register it in `METHODS`.
- Functions in `analysis/` skip the first `n_trivial` components of a `Decomposition`, so they work for any method.

Every module starts with a docstring describing its role in the pipeline and what its functions do.

## Clusters and the visual test

After the pipeline (and `scripts/embed.py` for the image embeddings), these scripts run in order:

| Step | Script | Writes |
|---|---|---|
| How many components are real (for the report only) | `scripts/count_components.py` | `results/components_k150.json`, `results/null_comparison_k150.png` |
| Choose K and cluster photos (svd-reg, svd, pca) | `scripts/cluster.py` | `results/clusters/` (K stability table, per-method `clusters.csv`, `photo_clusters.csv`, `gallery.html`) |
| Visual test: can a photo's cluster be predicted from its image? | `scripts/visual_test.py` | `results/visual/<method>/visual_test.csv`, `confusion.png` |
| Summary | `scripts/final_summary.py` | `results/final_summary.md` |

- **Choosing K:** K is the candidate with the most stable svd-reg clustering across random halves of the collections, or the smallest K within 0.02 of it.
- **Visual test:** a cluster is *visual* if the lower end of its 95% bootstrap interval for recall is above 0.6, and *not visual* if the upper end is below 0.3. These thresholds were fixed before the test was run.

## Future work

- **Matching clusters across runs and methods** with the assignment problem: pair up clusters from two runs to maximize their overlap. This is a linear program whose optimal solution is integral (a perfect matching), so it can be solved exactly. The matched overlaps give a stability score for each cluster, not just for the whole clustering.
- **Describing each cluster with a few keywords** using an L1-penalized (sparse) classifier that predicts cluster membership from collection titles or keywords. The penalty keeps only a small set of words with nonzero weight.
