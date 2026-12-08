"""Stage 3 (and later steps): analysis of a Decomposition and of its scores.

Pipeline role: scripts/analyze.py calls the stage-3 modules for each method
and writes results/<method>/ and results/comparison.txt; the later scripts
(features, cluster, visual_test, era_*) use the others. Every function takes
a Decomposition or plain arrays, so it works for any method.

Stage 3 (scripts/analyze.py):
  scores.py       degree-adjusted and row-normalized scores, effective sizes
  null.py         comparison against noise (shuffled matrices, parallel analysis)
  spectrum.py     singular values, gaps, scree and noise plots, sanity checks,
                  top collection titles
  popularity.py   how much each component tracks photo popularity (raw and
                  degree-adjusted)
  stability.py    subspace stability (principal angles) and single-vector stability
  gallery.py      patterns.html: top and bottom collections and photos per component

After the pipeline:
  features.py     stage 4 feature tests: which information explains each
                  component (scripts/features.py)
  cluster.py      clustering photos on their component scores (scripts/cluster.py)
  visual.py       visual test: can a photo's cluster be predicted from its
                  image? (scripts/visual_test.py)
  era.py          exploratory upload-era follow-up (scripts/era_analysis.py)
  era_predict.py  cross-validated prediction for the era feature test
                  (scripts/era_features.py)
  image_stats.py  low-level image statistics (era feature test)
  file_features.py  file and camera details (era feature test)
  era_posthoc.py  helpers for the post-hoc era follow-up (scripts/era_followup.py)

Shared conventions: functions skip the first decomp.n_trivial components. The
stage-3 tables number components from 1 counting trivial ones (so svd's first
non-trivial component is component 2); the era scripts instead number
non-trivial components from 1 ("svd c1" is the pipeline's component 2).
"""
