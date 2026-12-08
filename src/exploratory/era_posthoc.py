"""Helpers for the post-hoc follow-up to the upload-era test (scripts/exploratory/era_followup.py).

ADDED AFTER SEEING THE RESULTS of scripts/exploratory/era_features.py; nothing here was
planned in advance. Pure functions on arrays; reads no files.

  year_quarter         "2019Q3"-style upload period for each timestamp
  one_hot              0/1 columns for each category (sorted), NaN rows for missing
  top_loadings         collections with the largest positive and negative
                       loadings (raw Vt, as src.analysis.spectrum.top_titles)
  extreme_photo_median median of a value over the n highest- and n lowest-
                       scoring photos
  keyword_collections  collections whose title contains a keyword as a whole
                       word (case-insensitive)
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def year_quarter(timestamps) -> np.ndarray:
    """Calendar year and quarter of each timestamp ("2019Q3"); None if missing."""
    t = pd.to_datetime(pd.Series(timestamps), format="ISO8601", utc=True, errors="coerce")
    out = t.dt.year.astype("Int64").astype(str) + "Q" + t.dt.quarter.astype("Int64").astype(str)
    return np.where(t.isna(), None, out).astype(object)


def one_hot(values) -> tuple[np.ndarray, list[str]]:
    """(n, k) float 0/1 matrix over the sorted distinct non-missing values, and their names.

    Rows whose value is missing (None or NaN) are all NaN.
    """
    v = pd.Series(list(values), dtype=object)
    missing = v.isna().to_numpy()
    cats = sorted(v[~missing].unique())
    X = (v.to_numpy()[:, None] == np.array(cats, dtype=object)[None, :]).astype(float)
    X[missing] = np.nan
    return X, cats


def top_loadings(v: np.ndarray, titles, sizes, n: int = 10) -> pd.DataFrame:
    """The n collections with the largest positive and the n with the largest negative loadings.

    ``v`` is one row of Vt (raw collection scores). Returns columns side
    ("positive"/"negative"), rank, title (stripped), size, loading.
    """
    v = np.asarray(v, dtype=float)
    titles = np.asarray([str(t).strip() for t in titles], dtype=object)
    sizes = np.asarray(sizes)
    rows = []
    for side, idx in (("positive", np.argsort(-v)[:n]), ("negative", np.argsort(v)[:n])):
        for rank, i in enumerate(idx, 1):
            rows.append({"side": side, "rank": rank, "title": titles[i],
                         "size": int(sizes[i]), "loading": float(v[i])})
    return pd.DataFrame(rows)


def extreme_photo_median(scores: np.ndarray, values: np.ndarray, n: int = 300) -> dict:
    """Median of ``values`` over the n highest- and the n lowest-scoring photos.

    Photos with a missing score or value are skipped.
    """
    scores, values = np.asarray(scores, dtype=float), np.asarray(values, dtype=float)
    ok = ~np.isnan(scores) & ~np.isnan(values)
    s, x = scores[ok], values[ok]
    order = np.argsort(s)
    return {"high": float(np.median(x[order[-n:]])), "low": float(np.median(x[order[:n]])),
            "n": int(min(n, len(s)))}


def keyword_collections(titles, keyword: str) -> np.ndarray:
    """Boolean mask: title contains ``keyword`` as a whole word, ignoring case.

    "new" matches "New photos" and "new york", not "newborn" or "renew".
    """
    pat = re.compile(rf"\b{re.escape(keyword)}\b", re.IGNORECASE)
    return np.array([bool(pat.search(str(t))) for t in titles], dtype=bool)
