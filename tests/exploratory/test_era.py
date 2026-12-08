"""Tests for src/exploratory/era.py (exploratory upload-era follow-up)."""

import numpy as np
import pandas as pd
import pytest

from src.exploratory.era import (
    cluster_era_table,
    component_predictability,
    cv_ridge,
    cv_ridge_with_control,
    decimal_year,
    kruskal_year,
    photo_metadata,
    predict_year,
)
from src.utils import load_embeddings


def test_decimal_year_mixed_formats():
    # The raw files mix timestamps with and without fractional seconds.
    y = decimal_year(["2020-01-01 00:00:00", "2019-07-02 12:00:00.123456", None])
    assert y[0] == pytest.approx(2020.0)
    assert y[1] == pytest.approx(2019.5, abs=0.002)
    assert np.isnan(y[2])


def test_photo_metadata_order_and_portrait():
    photos = pd.DataFrame({
        "photo_id": ["a", "b", "c"],
        "photo_submitted_at": ["2016-01-01 00:00:00", "2020-01-01 00:00:00.5", "2018-01-01 00:00:00"],
        "photo_width": ["100", "50", "80"],
        "photo_height": ["50", "100", "80"],
        "stats_views": ["10", "20", "30"],
        "stats_downloads": ["1", "2", "3"],
    })
    meta = photo_metadata(photos, ["b", "a", "c", "missing"])
    assert list(meta.index) == ["b", "a", "c", "missing"]
    assert meta["portrait"].tolist()[:3] == [1.0, 0.0, 0.0]  # square is not portrait
    assert np.isnan(meta.loc["missing", "portrait"])
    assert meta.loc["b", "upload_year"] == pytest.approx(2020.0)
    assert meta.loc["c", "downloads"] == 3


def test_load_embeddings_checks_order(tmp_path):
    E = np.array([[1.0, 0.0], [np.nan, np.nan], [0.0, 1.0]])
    np.save(tmp_path / "emb.npy", E)
    (tmp_path / "emb_ids.txt").write_text("x\ny\nz\n")
    _, mask = load_embeddings(tmp_path / "emb.npy", ["x", "y", "z"])
    assert mask.tolist() == [True, False, True]
    with pytest.raises(ValueError):
        load_embeddings(tmp_path / "emb.npy", ["y", "x", "z"])


def test_cv_ridge_recovers_linear_signal_and_control_is_near_zero():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 5))
    y = X @ np.array([2.0, -1.0, 0.5, 0.0, 0.0]) + 0.1 * rng.standard_normal(600)
    res = cv_ridge(X, y, folds=5, seed=0)
    assert res["r2_mean"] > 0.95
    assert len(res["r2_folds"]) == 5 and res["pred"].shape == y.shape
    ctrl = cv_ridge_with_control(X, y, folds=5, seed=0)
    assert ctrl["r2"] == pytest.approx(res["r2_mean"])
    assert abs(ctrl["r2_shuffled"]) < 0.05


def test_component_predictability_marks_the_better_feature_set():
    rng = np.random.default_rng(1)
    n = 500
    a, b = rng.standard_normal((n, 3)), rng.standard_normal((n, 2))
    scores = np.column_stack([a[:, 0] + 0.1 * rng.standard_normal(n),   # predicted by a
                              b[:, 1] + 0.1 * rng.standard_normal(n)])  # predicted by b
    t = component_predictability(scores, {"a": a, "b": b}, folds=5, seed=0)
    assert t["component"].tolist() == [1, 2]
    assert t.loc[0, "r2_a"] > 0.9 > t.loc[0, "r2_b"]
    assert t.loc[1, "r2_b"] > 0.9 > t.loc[1, "r2_a"]
    assert {"r2_a_sd", "r2_a_shuffled", "r2_b_shuffled"} <= set(t.columns)


def test_predict_year_beats_baseline_on_informative_features():
    rng = np.random.default_rng(2)
    year = rng.uniform(2014, 2024, 800)
    E = np.column_stack([year + 0.2 * rng.standard_normal(800), rng.standard_normal((800, 4))])
    res = predict_year(E, year, folds=5, seed=0)
    assert res["r2"] > 0.9
    assert res["median_abs_error_years"] < res["baseline_median_abs_error_years"]
    assert abs(res["r2_shuffled"]) < 0.05


def test_cluster_era_table_and_kruskal():
    clusters = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    year = np.array([2015.0, 2016, 2017, 2018, 2020, 2021, 2022, 2023])
    portrait = np.array([0.0, 0, 0, 1, 1, 1, 1, 0])
    t = cluster_era_table(clusters, year, portrait)
    assert t["median_year"].tolist() == [2016.5, 2021.5]
    assert t["portrait_share"].tolist() == [0.25, 0.75]
    assert t["iqr_years"].tolist() == pytest.approx([1.5, 1.5])
    kw = kruskal_year(clusters, year)
    assert kw["n_clusters"] == 2 and kw["n_photos"] == 8
    assert kw["p"] < 0.05 and 0 < kw["epsilon_squared"] <= 1
