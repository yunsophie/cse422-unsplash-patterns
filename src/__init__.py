"""CSE 422 final project: patterns in Unsplash photo collections.

The core is a pipeline of numbered scripts in scripts/. Each reads the
previous stage's files from disk, so any stage can be rerun alone. See
docs/project_map.md for every stage, its inputs and outputs.

    data/unsplash-lite/        raw Unsplash Lite TSV files (downloaded)
         |  scripts/01_clean.py       uses src/data.py, src/matrix.py
         v
    data/processed/            A.npz, photo_ids.txt, collections.csv,
         |                         photos.csv, clean_config.json
         |  scripts/02_decompose.py   uses src/decompose/
         v
    results/decomposition/     <method>.npz, <method>.json
         |  scripts/03_analyze.py     uses src/analysis/
         v
    results/<method>/          scree.png, patterns.html, stability.txt, summary.txt
    results/comparison.txt     all methods side by side
         |  scripts/04_features.py    uses src/analysis/features.py
         v
    results/features/          feature tests
         |  scripts/06_cluster.py     uses src/analysis/cluster.py
         v
    results/clusters/          K, clusters per method
         |  scripts/07_visual_test.py uses src/analysis/visual.py and the CLIP
         v                            embeddings (scripts/05_embed_clip.py)
    results/visual/            visual test

scripts/run_pipeline.py runs these six stages in order and skips stages whose
output is up to date; the CLIP embeddings run separately in the cse422-embed
environment. The exploratory upload-era analyses (src/exploratory/,
scripts/exploratory/) read these outputs and run separately.

Modules (-> means "imports from"):

    config.py     Config dataclass with every setting; command-line flags
    data.py       stage 1: read raw TSVs, clean rows, filter_pairs
    matrix.py     stage 1: sparse matrix, connected components,
                  save/load of data/processed/               -> data
    decompose/    stage 2: base.py (Decomposition, top_svd, save/load),
                  svd, svd_reg, pca, pca_normalized           -> decompose.base
    analysis/     stage 3: scores, null, spectrum, popularity,
                  stability, gallery; stage 4: features; then
                  cluster, visual                             -> decompose
    exploratory/  upload era: era, era_predict, era_posthoc,
                  image_stats, file_features    -> analysis, decompose
    utils.py      small helpers shared by several modules (load_embeddings, f3)

Rules that keep the stages independent:
  - Only data.py reads the raw files. matrix.py defines the formats of the
    files in data/processed/ and the functions that save and load them.
  - A method in decompose/ takes a matrix and returns a Decomposition; it does
    no file reading and no cleaning.
  - Functions in analysis/ take a Decomposition and work for any method. They
    skip the first decomp.n_trivial components, and only write to paths they
    are given.
  - Settings come from config.py. The scripts are where modules are combined.
"""
