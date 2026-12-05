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
| 3. Analyze | `scripts/analyze.py` | `data/processed/`, `results/decomposition/` | `results/<method>/`: `scree.png`, `patterns.html`, `stability.txt`, `summary.txt`; and `results/comparison.txt` |

- **Clean** drops missing IDs, duplicate pairs and Unsplash's editorial topic rows. It keeps photos in at least 5 collections and collections with at least 5 photos, then keeps the largest connected component.
- **Decompose** runs `svd` (the normalized matrix D_p^-1/2 A D_c^-1/2) and `pca` (A with its columns centered) with k = 30 components.
- **Analyze** reports singular values, gaps, SVD sanity checks, fringe-group counts, popularity correlations, split-half stability, and a photo gallery for each component.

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
    svd.py               "svd": normalized matrix D_p^-1/2 A D_c^-1/2 (component 1 is trivial)
    pca.py               "pca": A with columns centered, via a LinearOperator (never dense)
    __init__.py          METHODS = {"svd": svd.fit, "pca": pca.fit}
  analysis/            stage 3: functions take a Decomposition and work for any method
    spectrum.py          singular values, gaps, scree plot, SVD sanity checks, fringe counts
    popularity.py        how much each component tracks photo popularity (Spearman)
    stability.py         split-half stability (takes the fit function as an argument)
    gallery.py           patterns.html: top and bottom collections and photos per component
scripts/
  clean.py             stage 1   data/unsplash-lite/  -> data/processed/
  decompose.py         stage 2   data/processed/      -> results/decomposition/
  analyze.py           stage 3   results/decomposition/ -> results/<method>/, results/comparison.txt
  run_pipeline.py      runs the three stages, skipping up-to-date ones (--force reruns all)
tests/
  test_cleaning.py     stage 1     test_decompose.py   stage 2
  test_analysis.py     stage 3     test_pipeline.py    end to end on a generated dataset
```

Rules that keep the stages independent:
- Only `data.py` reads the raw files. `matrix.py` owns the file formats in `data/processed/`.
- A method in `decompose/` takes a matrix and returns a `Decomposition`, with no file reading or cleaning. To add a method, add a file with a `fit` function and register it in `METHODS`.
- Functions in `analysis/` skip the first `n_trivial` components of a `Decomposition`, so they work for any method.

Every file starts with a docstring saying which stage it belongs to, what uses it, and what each function does.
