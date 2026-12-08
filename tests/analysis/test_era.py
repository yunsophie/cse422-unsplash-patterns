"""Tests for the upload-time stage (src/analysis/era.py): steps (a) to (d)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from conftest import planted_matrix
from src.analysis import era
from src.decompose import get_fit


def dates_for(n, seed=0):
    rng = np.random.default_rng(seed)
    days = np.cumsum(rng.integers(1, 4, n))     # strictly increasing: no tied dates
    return pd.Series(pd.Timestamp("2015-01-01", tz="UTC") + pd.to_timedelta(days, unit="D"))


# --- (a) correlation ------------------------------------------------------------------


def test_component_scores_count_the_trivial_component(random_01):
    d = get_fit("svd")(random_01, 6, 0)
    scores, numbers = era.component_scores(d, random_01, n=3)
    assert numbers == [2, 3, 4] and scores.shape == (random_01.shape[0], 3)


def test_correlations_flag_the_strongest():
    n = 200
    dates = dates_for(n)
    t = np.arange(n, dtype=float)              # dates are sorted, so rank = position
    rng = np.random.default_rng(1)
    scores = np.column_stack([t, -t, rng.standard_normal(n), t + 80 * rng.standard_normal(n)])
    out = era.correlations(scores, [2, 3, 4, 5], dates, n_flag=2)
    assert out["spearman"][0] == pytest.approx(1.0) and out["spearman"][1] == pytest.approx(-1.0)
    assert out["flagged"].tolist() == [True, True, False, False]
    assert out["component"].tolist() == [2, 3, 4, 5]


def test_correlations_skip_missing_dates():
    dates = dates_for(50)
    dates[3] = pd.NaT
    y = np.arange(50, dtype=float)[:, None]
    assert era.correlations(y, [2], dates, n_flag=1)["spearman"][0] == pytest.approx(1.0)


# --- (b) description -----------------------------------------------------------------


def test_save_lags_are_medians_per_collection():
    ids = ["a", "b", "c"]
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-11"], utc=True))
    pairs = pd.DataFrame({
        "photo_id": ["a", "b", "c", "a"],
        "collection_id": ["X", "X", "X", "Y"],
        "photo_collected_at": ["2020-01-02", "2020-01-04", "2020-01-21", "2020-03-01"],
    })
    lags = era.save_lags(pairs, dates, ids)
    assert lags["X"] == pytest.approx(3.0)      # lags 1, 3, 10 days
    assert lags["Y"] == pytest.approx(60.0)


def test_top_collections_both_sides_with_size_and_lag():
    v = np.array([0.5, -0.9, 0.1, -0.2, 0.7])
    lags = pd.Series({"c0": 1.0, "c1": 2.0, "c4": 5.0})
    t = era.top_collections(v, ["c0", "c1", "c2", "c3", "c4"], [" A", "B", "C", "D", "E"],
                            [10, 11, 12, 13, 14], lags, n=2)
    pos, neg = t[t.side == "positive"], t[t.side == "negative"]
    assert pos["title"].tolist() == ["E", "A"] and pos["size"].tolist() == [14, 10]
    assert neg["collection_id"].tolist() == ["c1", "c3"]
    assert pos["median_save_lag_days"].tolist() == [5.0, 1.0]
    assert np.isnan(neg["median_save_lag_days"].iloc[1])   # no saves recorded


# --- (c) time beyond image and photographer --------------------------------------------


def synthetic_blocks(n=400, seed=0):
    rng = np.random.default_rng(seed)
    clip = rng.standard_normal((n, 8))
    users = np.array([f"u{i}" for i in rng.integers(0, 20, n)], dtype=object)
    from src.analysis.features import one_hot
    dates = dates_for(n, seed)
    return clip, one_hot(users), dates, era.model_blocks(clip, one_hot(users), dates)


def test_nested_r2_upload_year_gain():
    clip, _, dates, blocks = synthetic_blocks()
    year = dates.dt.year.to_numpy(float)
    rng = np.random.default_rng(2)
    y_time = (year - year.mean()) + 0.1 * rng.standard_normal(len(year))
    y_image = clip[:, 0] + 0.1 * rng.standard_normal(len(year))
    r = era.nested_r2(blocks, np.column_stack([y_time, y_image]))
    assert r.loc[0, "gain_year"] > 0.8               # time-driven: year adds a lot
    assert r.loc[1, "clip"] > 0.9 and abs(r.loc[1, "gain_year"]) < 0.05
    assert list(r.columns) == ["clip", "clip_photographer", "clip_photographer_year", "gain_year"]


# --- (d) one-collection check -----------------------------------------------------------


def test_one_collection_check_drops_that_collections_photos():
    A, _ = planted_matrix(n_groups=4, photos_per=100, colls_per=8, p_in=0.3, p_out=0.02, seed=3)
    n = A.shape[0]
    clip, P, dates, blocks = synthetic_blocks(n)
    v = np.zeros(A.shape[1])
    v[5] = -2.0                                       # largest |weight|: collection 5
    v[1] = 1.0
    y = np.arange(n, dtype=float) + np.random.default_rng(4).standard_normal(n) * 50
    res = era.one_collection_check(A, v, y, dates, blocks)
    in_c = np.asarray(A.tocsc()[:, 5].todense()).ravel() > 0
    assert res["collection_index"] == 5 and res["photos_dropped"] == int(in_c.sum())
    t = dates[~in_c].astype("int64").to_numpy()
    assert res["spearman"] == pytest.approx(spearmanr(y[~in_c], t).statistic)
    assert {"clip", "clip_photographer", "clip_photographer_year", "gain_year"} <= set(res)
