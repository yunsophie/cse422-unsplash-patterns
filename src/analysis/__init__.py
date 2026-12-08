"""Core analysis of a Decomposition and of its scores (stages 3, 4, 6 and 7).

Pipeline role: scripts/03_analyze.py calls the stage-3 modules for each method
and writes results/<method>/ and results/comparison.txt; scripts/04_features.py,
06_cluster.py and 07_visual_test.py use the others. Every function takes a
Decomposition or plain arrays, so it works for any method. The exploratory
upload-era modules are in src/exploratory/.

Stage 3 (scripts/03_analyze.py):
  scores.py       degree-adjusted and row-normalized scores, effective sizes
  null.py         comparison against noise (shuffled matrices, parallel analysis)
  spectrum.py     singular values, gaps, scree and noise plots, sanity checks,
                  top collection titles
  popularity.py   how much each component tracks photo popularity (raw and
                  degree-adjusted)
  stability.py    subspace stability (principal angles) and single-vector stability
  gallery.py      patterns.html: top and bottom collections and photos per component

Later stages:
  features.py     stage 4 feature tests: which information explains each
                  component (scripts/04_features.py)
  cluster.py      clustering photos on their component scores (scripts/06_cluster.py)
  visual.py       visual test: can a photo's cluster be predicted from its
                  image? (scripts/07_visual_test.py)

Shared conventions: functions skip the first decomp.n_trivial components. The
stage-3 tables number components from 1 counting trivial ones (so svd's first
non-trivial component is component 2); the era scripts instead number
non-trivial components from 1 ("svd c1" is the pipeline's component 2).
"""
