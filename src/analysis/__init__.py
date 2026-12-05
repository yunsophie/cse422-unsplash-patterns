"""Stage 3: analysis of a Decomposition. Every function works for any method.

Pipeline role: scripts/analyze.py calls these for each method and writes the
results to results/<method>/ and results/comparison.txt. Imports only from
src/decompose/.

  spectrum.py    singular values and gaps, share of total, scree plot, SVD
                 sanity checks, fringe counts      -> scree.png, summary.txt
  popularity.py  Spearman(collections per photo, |score|)    -> summary.txt
  stability.py   split-half stability; takes the method's fit function as an
                 argument                                    -> stability.txt
  gallery.py     top and bottom collections and photos per component
                                                             -> patterns.html

Shared conventions: functions skip the first decomp.n_trivial components, and
tables number components from 1, counting trivial ones too (so normalized
SVD's first non-trivial component is component 2).
"""
