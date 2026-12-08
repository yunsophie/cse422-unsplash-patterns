"""Cross-validated prediction for the upload-era test: can image features see the era?

Pipeline role: exploratory follow-up, used by scripts/exploratory/era_features.py. Pure
functions on arrays; reads no files.

  decimal_year       timestamps -> years with decimals (2018.5 = mid-2018)
  ridge_model        StandardScaler + RidgeCV(alphas = RIDGE_ALPHAS), one
                     penalty chosen per target by leave-one-out (GCV) on the
                     training fold only
  hgb_model          HistGradientBoostingRegressor, default settings, early
                     stopping on, fixed seed
  cv_evaluate        K-fold (shuffled, seed 0) out-of-fold R^2 and median
                     absolute error for every target column, plus the same
                     for a shuffled-target control (rows of the targets
                     permuted once); everything is fit inside each training
                     fold, so the test fold is never seen
  era_label          the fixed decision rule: "largely invisible to images",
                     "partly visible" or "visible"

R^2 is computed on each held-out fold and averaged over folds.

Fitting several targets at once with RidgeCV(alpha_per_target=True) gives the
same predictions as fitting each separately: X is standardized the same way,
the intercept is fit per target, and each target gets its own penalty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDS = 5
SEED = 0
RIDGE_ALPHAS = np.logspace(-2, 4, 13)

INVISIBLE = "largely invisible to images"
PARTLY = "partly visible"
VISIBLE = "visible"
UNDEFINED = "undefined (time baseline R^2 <= 0)"


def decimal_year(timestamps) -> np.ndarray:
    """Timestamps (ISO 8601 strings or datetimes) as years with decimals; NaN if missing.

    The fraction is the share of the calendar year (365 or 366 days) elapsed,
    so 2018-07-02T12:00 is about 2018.5. Accepts timestamps with or without
    fractional seconds (the Unsplash files mix both).
    """
    t = pd.to_datetime(pd.Series(timestamps), format="ISO8601", utc=True, errors="coerce")
    start = pd.to_datetime(t.dt.year.astype("Int64").astype(str) + "-01-01",
                           utc=True, errors="coerce")
    days = np.where(t.dt.is_leap_year, 366.0, 365.0)
    frac = (t - start).dt.total_seconds().to_numpy(float) / (days * 86400.0)
    return t.dt.year.to_numpy(float) + frac


def ridge_model():
    """Standardize, then ridge with its penalty chosen per target on the training data."""
    return make_pipeline(StandardScaler(),
                         RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True))


def hgb_model(seed: int = SEED):
    """Gradient-boosted trees: default settings, early stopping on, fixed seed."""
    return HistGradientBoostingRegressor(early_stopping=True, random_state=seed)


def kfold_splits(n: int, folds: int = FOLDS, seed: int = SEED) -> list:
    """The (train, test) index pairs used everywhere: KFold, shuffled, fixed seed."""
    return list(KFold(folds, shuffle=True, random_state=seed).split(np.zeros((n, 1))))


def shuffled_targets(Y: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Y with its rows randomly permuted once (the shuffled-target control)."""
    return Y[np.random.default_rng(seed).permutation(len(Y))]


def _as_2d(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[:, None] if a.ndim == 1 else a


def cv_predict(model: str, X, Y, splits) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Out-of-fold predictions of every column of Y from X.

    ``model`` is "ridge" or "hgb". Returns (pred (n, t), r2 per fold (k, t),
    chosen ridge penalties (k, t) or None for hgb).
    """
    X, Y = _as_2d(X), _as_2d(Y)
    pred = np.empty_like(Y)
    r2 = np.empty((len(splits), Y.shape[1]))
    alphas = np.empty_like(r2) if model == "ridge" else None
    for f, (train, test) in enumerate(splits):
        if model == "ridge":
            m = ridge_model().fit(X[train], Y[train])
            pred[test] = _as_2d(m.predict(X[test]))
            alphas[f] = np.broadcast_to(m[-1].alpha_, (Y.shape[1],))
        elif model == "hgb":
            for t in range(Y.shape[1]):
                pred[test, t] = hgb_model().fit(X[train], Y[train, t]).predict(X[test])
        else:
            raise ValueError(f"unknown model {model!r}")
        for t in range(Y.shape[1]):
            r2[f, t] = r2_score(Y[test, t], pred[test, t])
    return pred, r2, alphas


def cv_evaluate(model: str, X, Y, folds: int = FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Cross-validated R^2 for every target column, with a shuffled-target control.

    One row per column of Y (in order): r2 (mean over folds), r2_sd,
    median_abs_error (of the out-of-fold predictions), and the same three for
    the control (rows of Y permuted once with ``seed``, same folds and model),
    plus, for ridge, the share of fold fits whose penalty hit the largest or
    smallest alpha in the grid.
    """
    Y = _as_2d(Y)
    splits = kfold_splits(len(Y), folds, seed)
    Ys = shuffled_targets(Y, seed)
    both = np.hstack([Y, Ys])
    pred, r2, alphas = cv_predict(model, X, both, splits)
    t = Y.shape[1]
    err = np.median(np.abs(pred - both), axis=0)
    out = pd.DataFrame({
        "target_index": np.arange(t),
        "r2": r2[:, :t].mean(axis=0),
        "r2_sd": r2[:, :t].std(axis=0),
        "median_abs_error": err[:t],
        "r2_shuffled": r2[:, t:].mean(axis=0),
        "r2_shuffled_sd": r2[:, t:].std(axis=0),
        "median_abs_error_shuffled": err[t:],
    })
    if alphas is not None:
        out["alpha_at_grid_edge"] = ((alphas[:, :t] >= RIDGE_ALPHAS.max())
                                     | (alphas[:, :t] <= RIDGE_ALPHAS.min())).mean(axis=0)
    return out


def era_label(best_image_r2: float, baseline_r2: float) -> str:
    """The fixed decision rule for an era component.

    Compares the best cross-validated R^2 from image content with the time
    baseline's: below half the baseline -> "largely invisible to images"; at
    least the baseline -> "visible"; in between -> "partly visible". If the
    baseline R^2 is not positive the rule does not apply.
    """
    if not baseline_r2 > 0:
        return UNDEFINED
    if best_image_r2 < 0.5 * baseline_r2:
        return INVISIBLE
    if best_image_r2 >= baseline_r2:
        return VISIBLE
    return PARTLY
