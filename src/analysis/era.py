"""Exploratory follow-up: how much of the component structure is upload era?

Pipeline role: used by scripts/era_analysis.py, scripts/explore_metadata.py and
scripts/make_figures.py. Reads nothing by itself except the embedding file in
load_embeddings; callers pass in photos, scores and cluster labels.

Background: an exploratory scan (scripts/explore_metadata.py) found that
several components correlate with the photo's upload date about as strongly
as with any subject feature. This module tests that more carefully:

  decimal_year            timestamps -> years with decimals (2019.5 = mid-2019)
  photo_metadata          upload year, portrait flag, views and downloads for
                          each photo, in the order of photo_ids
  load_embeddings         CLIP embeddings aligned to photo_ids, with a mask of
                          the rows that have one (3 photos have NaN rows)
  cv_ridge                5-fold cross-validated ridge regression: R^2 per fold
                          and out-of-fold predictions; standardizing and the
                          choice of the ridge penalty happen inside each
                          training fold, so the test fold is never seen
  cv_ridge_with_control   cv_ridge on the real target and on a randomly
                          permuted copy of it (the shuffled-target control)
  component_predictability  cv_ridge_with_control for every score column and
                          feature set
  cluster_era_table       median upload year, interquartile range and portrait
                          share per cluster
  kruskal_year            Kruskal-Wallis test of upload year across clusters,
                          with the epsilon-squared effect size
  predict_year            can CLIP predict upload year? R^2 and median absolute
                          error, against a predict-the-training-median baseline

These are exploratory analyses chosen after looking at the data, not tests
planned in advance; p-values here do not correct for that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDS = 5
N_COMPONENTS = 10  # first non-trivial components analyzed
RIDGE_ALPHAS = np.logspace(-2, 5, 15)  # chosen by RidgeCV inside each training fold


# ---------------------------------------------------------------- inputs

def decimal_year(timestamps) -> np.ndarray:
    """Timestamps (strings or datetimes) as years with decimals; NaN if missing.

    Accepts ISO 8601 with or without fractional seconds (the Unsplash files mix
    both: the earliest uploads have none).
    """
    t = pd.to_datetime(pd.Series(timestamps), format="ISO8601", utc=True, errors="coerce")
    start = pd.to_datetime(t.dt.year.astype("Int64").astype(str) + "-01-01",
                           utc=True, errors="coerce")
    days_in_year = np.where(t.dt.is_leap_year, 366.0, 365.0)
    frac = (t - start).dt.total_seconds().to_numpy(float) / (days_in_year * 86400.0)
    return t.dt.year.to_numpy(float) + frac


def photo_metadata(photos: pd.DataFrame, photo_ids) -> pd.DataFrame:
    """Upload year, portrait flag, size, views and downloads, one row per photo_id.

    ``photos`` is the raw photos table (src.data.read_photos). ``portrait`` is
    True when the photo is taller than it is wide (square photos are not
    portrait). Photos missing from ``photos`` get NaN.
    """
    p = photos.set_index("photo_id").reindex(pd.Index(list(photo_ids), name="photo_id"))
    num = lambda c: pd.to_numeric(p[c], errors="coerce").to_numpy(float)  # noqa: E731
    width, height = num("photo_width"), num("photo_height")
    out = pd.DataFrame({
        "upload_year": decimal_year(p["photo_submitted_at"].to_numpy()),
        "portrait": np.where(np.isnan(width) | np.isnan(height), np.nan,
                             (height > width).astype(float)),
        "width": width,
        "height": height,
        "views": num("stats_views"),
        "downloads": num("stats_downloads"),
    }, index=p.index)
    return out


def load_embeddings(emb_path: Path, photo_ids) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings in the order of ``photo_ids``, and a mask of rows without NaN.

    Raises ValueError if the embedding file's IDs are not exactly photo_ids.
    """
    emb_path = Path(emb_path)
    E = np.load(emb_path)
    ids = emb_path.with_name(emb_path.stem + "_ids.txt").read_text(encoding="utf-8").splitlines()
    if ids != list(photo_ids) or len(E) != len(ids):
        raise ValueError(f"{emb_path} rows do not match photo_ids.txt")
    return E, ~np.isnan(E).any(axis=1)


# ---------------------------------------------------------------- regression

def ridge_model():
    """Standardize, then ridge regression with the penalty chosen on the training data."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))


def cv_ridge(X: np.ndarray, y: np.ndarray, folds: int = FOLDS, seed: int = 0) -> dict:
    """K-fold cross-validated ridge regression of y on X.

    Returns {"r2_mean", "r2_sd", "r2_folds", "pred"}: R^2 on each held-out
    fold, their mean and s.d., and the out-of-fold prediction for every row.
    """
    X = np.asarray(X, dtype=float)
    X = X[:, None] if X.ndim == 1 else X
    y = np.asarray(y, dtype=float)
    pred = np.empty_like(y)
    scores = []
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(X):
        model = ridge_model().fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        scores.append(r2_score(y[test], pred[test]))
    return {"r2_mean": float(np.mean(scores)), "r2_sd": float(np.std(scores)),
            "r2_folds": scores, "pred": pred}


def cv_ridge_with_control(X: np.ndarray, y: np.ndarray, folds: int = FOLDS,
                          seed: int = 0) -> dict:
    """cv_ridge on y and on a random permutation of y (same folds and model)."""
    real = cv_ridge(X, y, folds, seed)
    y_shuffled = np.random.default_rng(seed).permutation(np.asarray(y, dtype=float))
    control = cv_ridge(X, y_shuffled, folds, seed)
    return {"r2": real["r2_mean"], "r2_sd": real["r2_sd"], "r2_shuffled": control["r2_mean"]}


def component_predictability(scores: np.ndarray, feature_sets: dict[str, np.ndarray],
                             folds: int = FOLDS, seed: int = 0) -> pd.DataFrame:
    """Cross-validated R^2 of each score column from each feature set.

    ``scores`` is (n_photos, n_components), column c = non-trivial component
    c + 1; every feature set has the same rows. Returns one row per component
    with ``r2_<set>``, ``r2_<set>_sd`` and ``r2_<set>_shuffled`` columns.
    """
    rows = []
    for c in range(scores.shape[1]):
        row = {"component": c + 1}
        for name, X in feature_sets.items():
            res = cv_ridge_with_control(X, scores[:, c], folds, seed)
            row[f"r2_{name}"] = res["r2"]
            row[f"r2_{name}_sd"] = res["r2_sd"]
            row[f"r2_{name}_shuffled"] = res["r2_shuffled"]
        rows.append(row)
    return pd.DataFrame(rows)


def predict_year(E: np.ndarray, year: np.ndarray, folds: int = FOLDS, seed: int = 0) -> dict:
    """Cross-validated ridge regression from embeddings to upload year.

    Returns R^2 (mean and s.d. over folds), the median absolute error in years
    of the out-of-fold predictions, the same error for a baseline that
    predicts the training fold's median year, and the shuffled-target R^2.
    """
    year = np.asarray(year, dtype=float)
    res = cv_ridge(E, year, folds, seed)
    baseline = np.empty_like(year)
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(E):
        baseline[test] = np.median(year[train])
    control = cv_ridge(E, np.random.default_rng(seed).permutation(year), folds, seed)
    return {
        "n_photos": int(len(year)),
        "r2": res["r2_mean"],
        "r2_sd": res["r2_sd"],
        "median_abs_error_years": float(np.median(np.abs(res["pred"] - year))),
        "baseline_median_abs_error_years": float(np.median(np.abs(baseline - year))),
        "r2_shuffled": control["r2_mean"],
    }


# ---------------------------------------------------------------- clusters

def cluster_era_table(clusters: np.ndarray, year: np.ndarray, portrait: np.ndarray) -> pd.DataFrame:
    """Per cluster: photo count, median upload year, quartiles and IQR, portrait share."""
    df = pd.DataFrame({"cluster": clusters, "year": year, "portrait": portrait})
    g = df.groupby("cluster")
    out = pd.DataFrame({
        "n_photos": g.size(),
        "median_year": g["year"].median(),
        "q25_year": g["year"].quantile(0.25),
        "q75_year": g["year"].quantile(0.75),
        "portrait_share": g["portrait"].mean(),
    })
    out["iqr_years"] = out["q75_year"] - out["q25_year"]
    return out.reset_index()


def kruskal_year(clusters: np.ndarray, year: np.ndarray) -> dict:
    """Kruskal-Wallis H test of upload year across clusters.

    epsilon_squared = H / (n - 1) is the share of the rank variance explained by
    cluster (0 = none, 1 = all); with ~22,000 photos almost any difference
    gives a tiny p-value, so read the effect size.
    """
    df = pd.DataFrame({"cluster": clusters, "year": year}).dropna()
    groups = [g["year"].to_numpy() for _, g in df.groupby("cluster")]
    H, p = kruskal(*groups)
    n = len(df)
    return {"H": float(H), "p": float(p), "n_photos": n, "n_clusters": len(groups),
            "epsilon_squared": float(H / (n - 1))}
