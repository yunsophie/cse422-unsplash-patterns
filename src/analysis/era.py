"""Upload time: do some components track when photos were uploaded?

Pipeline role: used by scripts/08_era.py (and scripts/figures/make_figures.py
for the upload dates). The model pieces come from features.py, so the folds,
alpha selection and photographer reduction are those of the feature tests.

Components are numbered as in the feature tests, counting the trivial first
component (for svd and svd-reg the first real component is 2).

  component_scores     degree-adjusted scores of the first non-trivial components
  upload_dates         photo_submitted_at as UTC timestamps, in photo order
  correlations         (a) Spearman(score, upload date) per component; the
                       strongest |rho| are flagged
  save_lags            median days from upload to save, per collection
  top_collections      (b) the collections with the largest +/- loadings
  nested_r2            (c) R^2 of CLIP, + photographer, + upload year
  one_collection_check (d) drop the photos of the collection with the largest
                       weight on a component, then redo (a) and (c)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

from src.analysis.features import cross_validated_r2, one_hot
from src.analysis.scores import degree_adjusted

METHODS = ["svd", "svd-reg"]
N_COMPONENTS = 15  # first non-trivial components examined
N_FLAGGED = 3  # strongest |rho| per method
N_COLLECTIONS = 5  # top collections per side


def component_scores(decomp, A, n: int = N_COMPONENTS) -> tuple[np.ndarray, list[int]]:
    """(photos x n) degree-adjusted scores and their component numbers (trivial counted)."""
    idx = decomp.nontrivial(n)
    return degree_adjusted(decomp, A)[:, idx], [j + 1 for j in idx]


def upload_dates(photos: pd.DataFrame, photo_ids) -> pd.Series:
    """photo_submitted_at for each photo ID, as UTC timestamps (NaT if missing)."""
    s = photos.set_index("photo_id")["photo_submitted_at"].reindex(list(photo_ids))
    return pd.to_datetime(s, format="ISO8601", utc=True, errors="coerce").reset_index(drop=True)


def correlations(scores: np.ndarray, numbers: list[int], dates: pd.Series,
                 n_flag: int = N_FLAGGED) -> pd.DataFrame:
    """(a) Spearman(score, upload date) per component; flag the n_flag largest |rho|."""
    ok = dates.notna().to_numpy()
    t = dates[ok].astype("int64").to_numpy()
    rho = [spearmanr(scores[ok, c], t).statistic for c in range(scores.shape[1])]
    out = pd.DataFrame({"component": numbers, "spearman": rho})
    out["flagged"] = out.index.isin(out["spearman"].abs().nlargest(n_flag).index)
    return out


def save_lags(pairs: pd.DataFrame, dates: pd.Series, photo_ids) -> pd.Series:
    """Median days from upload to save for each collection_id.

    ``pairs`` has photo_id, collection_id and photo_collected_at (one row per save).
    """
    up = pd.Series(dates.to_numpy(), index=list(photo_ids))
    saved = pd.to_datetime(pairs["photo_collected_at"], format="ISO8601", utc=True,
                           errors="coerce")
    lag = (saved.to_numpy() - up.reindex(pairs["photo_id"]).to_numpy()) / np.timedelta64(1, "D")
    return pd.Series(lag, index=pairs["collection_id"].to_numpy()).groupby(level=0).median()


def top_collections(v: np.ndarray, collection_ids, titles, sizes, lags: pd.Series,
                    n: int = N_COLLECTIONS) -> pd.DataFrame:
    """(b) The n collections with the largest positive and negative loadings v (a row of Vt)."""
    rows = []
    for side, idx in (("positive", np.argsort(-v)[:n]), ("negative", np.argsort(v)[:n])):
        for rank, j in enumerate(idx, 1):
            cid = collection_ids[j]
            rows.append({"side": side, "rank": rank, "collection_id": cid,
                         "title": str(titles[j]).strip(), "size": int(sizes[j]),
                         "loading": float(v[j]), "median_save_lag_days": lags.get(cid, np.nan)})
    return pd.DataFrame(rows)


def model_blocks(clip, photographers, dates: pd.Series) -> dict:
    """The three nested feature sets of (c), as lists of blocks for cross_validated_r2."""
    years = one_hot(dates.dt.year.astype("Int64").astype(str).replace("<NA>", ""))
    return {"clip": [clip], "clip_photographer": [clip, photographers],
            "clip_photographer_year": [clip, photographers, years]}


def nested_r2(blocks: dict, Y: np.ndarray, folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """(c) Held-out R^2 of each nested set for each column of Y, and the gain from upload year."""
    out = pd.DataFrame({k: cross_validated_r2(X, Y, folds, seed) for k, X in blocks.items()})
    out["gain_year"] = out["clip_photographer_year"] - out["clip_photographer"]
    return out


def _rows(X, keep: np.ndarray):
    return X[keep] if not sp.issparse(X) else sp.csr_matrix(X)[keep]


def one_collection_check(A, v: np.ndarray, y: np.ndarray, dates: pd.Series, blocks: dict,
                         folds: int = 5, seed: int = 0) -> dict:
    """(d) Drop the photos of the collection with the largest |loading| in v; redo (a) and (c).

    ``y`` is the component's degree-adjusted scores (the decomposition is not refit).
    """
    c = int(np.argmax(np.abs(v)))
    keep = np.asarray(A.tocsc()[:, c].todense()).ravel() == 0
    rho = correlations(y[keep, None], [0], dates[keep].reset_index(drop=True))["spearman"][0]
    sub = {k: [_rows(b, keep) for b in X] for k, X in blocks.items()}
    r2 = nested_r2(sub, y[keep, None], folds, seed).iloc[0].to_dict()
    return {"collection_index": c, "photos_dropped": int((~keep).sum()), "spearman": rho, **r2}
