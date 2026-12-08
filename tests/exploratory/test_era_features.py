"""Tests for the upload-era feature test: image statistics, DINOv2 preprocessing,
file features, and the cross-validated prediction code. No network, no torch."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.exploratory import era_predict as ep
from src.exploratory.file_features import file_features, make_columns
from src.exploratory.image_stats import COLUMNS, image_stats, stats_for_file

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("embed_dinov2",
                                               ROOT / "scripts" / "exploratory" / "embed_dinov2.py")
ed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ed)


# --- image statistics -----------------------------------------------------------------------


def solid(rgb, h=40, w=60):
    return np.broadcast_to(np.array(rgb, dtype=np.uint8), (h, w, 3)).copy()


def test_all_black():
    s = image_stats(solid([0, 0, 0]))
    assert set(s) == set(COLUMNS)
    for k in ["brightness_mean", "brightness_sd", "saturation_mean", "contrast",
              "colorfulness", "sharpness", "near_white", "hue_sin", "hue_cos"]:
        assert s[k] == pytest.approx(0.0, abs=1e-12), k
    assert s["near_black"] == 1.0
    assert s["aspect_ratio"] == pytest.approx(60 / 40)


def test_all_white():
    s = image_stats(solid([255, 255, 255]))
    assert s["brightness_mean"] == pytest.approx(1.0)
    assert s["brightness_sd"] == pytest.approx(0.0, abs=1e-12)
    assert s["saturation_mean"] == 0.0
    assert (s["hue_sin"], s["hue_cos"]) == (0.0, 0.0)  # no hue without saturation
    assert s["contrast"] == pytest.approx(0.0, abs=1e-9)
    assert s["colorfulness"] == pytest.approx(0.0, abs=1e-9)
    assert s["sharpness"] == pytest.approx(0.0, abs=1e-9)
    assert s["near_white"] == 1.0 and s["near_black"] == 0.0


def test_horizontal_gradient():
    ramp = np.tile(np.arange(256, dtype=np.uint8), (32, 1))  # 32 rows, 0..255 across
    s = image_stats(np.stack([ramp] * 3, axis=-1))
    assert s["brightness_mean"] == pytest.approx(127.5 / 255)
    assert s["brightness_sd"] == pytest.approx(np.sqrt((256**2 - 1) / 12) / 255)
    assert s["contrast"] == pytest.approx(np.sqrt((256**2 - 1) / 12), rel=1e-6)
    assert s["saturation_mean"] == 0.0
    assert s["colorfulness"] == pytest.approx(0.0, abs=1e-9)
    assert s["sharpness"] == pytest.approx(0.0, abs=1e-6)  # a linear ramp has no curvature
    assert s["near_black"] == pytest.approx(20 / 256)  # gray 0..19
    assert s["near_white"] == pytest.approx(20 / 256)  # gray 236..255
    assert s["aspect_ratio"] == pytest.approx(256 / 32)


def test_pure_red():
    s = image_stats(solid([255, 0, 0]))
    assert s["brightness_mean"] == pytest.approx(1.0)
    assert s["saturation_mean"] == pytest.approx(1.0)
    assert s["hue_sin"] == pytest.approx(0.0, abs=1e-12)
    assert s["hue_cos"] == pytest.approx(1.0)
    assert s["contrast"] == pytest.approx(0.0, abs=1e-9)
    # rg = 255, yb = 127.5, no spread: 0.3 * sqrt(255^2 + 127.5^2)
    assert s["colorfulness"] == pytest.approx(0.3 * np.hypot(255, 127.5))
    assert s["near_black"] == 0.0 and s["near_white"] == 0.0  # gray = 76.2


def test_sharp_edge_scores_higher_than_flat():
    img = solid([0, 0, 0])
    img[:, 30:] = 255
    assert image_stats(img)["sharpness"] > image_stats(solid([128, 128, 128]))["sharpness"]


def test_stats_for_missing_file(tmp_path):
    assert stats_for_file(tmp_path / "nope.jpg") is None


# --- DINOv2 preprocessing ---------------------------------------------------------------------


def write_png(path, rgb):
    Image.fromarray(rgb).save(path)


@pytest.mark.parametrize("size", [(224, 300), (224, 150), (500, 224), (224, 224)])
def test_preprocess_shape_and_determinism(size):
    w, h = size
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    a, b = ed.preprocess(img), ed.preprocess(img)
    assert a.shape == (3, 224, 224) and a.dtype == np.float32
    assert np.array_equal(a, b)


def test_preprocess_normalizes_with_imagenet_stats():
    x = ed.preprocess(Image.fromarray(solid([255, 0, 0], 224, 224)))
    expected = (np.array([1.0, 0.0, 0.0]) - ed.MEAN) / ed.STD
    assert np.allclose(x.reshape(3, -1).mean(axis=1), expected, atol=1e-5)


def test_resize_shorter_side():
    assert ed.resize_shorter(Image.new("RGB", (224, 150))).size == (334, 224)
    assert ed.resize_shorter(Image.new("RGB", (224, 448))).size == (224, 448)


def test_load_batch_keeps_photo_order(tmp_path):
    """Each row's array comes from that row's photo, whatever order rows are asked in."""
    ids = ["aaa", "bbb", "ccc", "ddd"]
    colors = {"aaa": [255, 0, 0], "bbb": [0, 255, 0], "ccc": [0, 0, 255]}  # ddd: no image
    for pid, c in colors.items():
        write_png(tmp_path / f"{pid}.jpg", solid(c, 230, 224))
    from concurrent.futures import ThreadPoolExecutor

    rows = [2, 3, 0, 1]
    with ThreadPoolExecutor(4) as pool:
        arrays, ok, errors = ed.load_batch(ids, rows, tmp_path, pool)
    assert ok == [0, 2, 3]  # positions in rows that worked
    assert errors == {"ddd": "no cached image"}
    for arr, pos in zip(arrays, ok):
        channel = int(np.argmax(arr.reshape(3, -1).mean(axis=1)))
        assert channel == int(np.argmax(colors[ids[rows[pos]]]))
    # deterministic: a second pass gives identical arrays
    with ThreadPoolExecutor(4) as pool:
        again, _, _ = ed.load_batch(ids, rows, tmp_path, pool)
    assert all(np.array_equal(a, b) for a, b in zip(arrays, again))


# --- file features -------------------------------------------------------------------------------


def photos_table():
    return pd.DataFrame({
        "photo_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
        "photo_width": ["4000", "3000", "2000", "1000", "500", "800"],
        "photo_height": ["3000", "4000", "2000", "1000", "500", "600"],
        "photo_featured": ["t", "f", "t", "t", np.nan, "t"],
        "exif_camera_make": ["Canon", " canon ", "SONY", np.nan, "  ", "Leica"],
    })


def test_file_features_one_hot_sums_to_one():
    df = file_features(photos_table(), ["p6", "p1", "p2", "p3", "p4", "p5"], top_makes=2)
    cols = make_columns(df)
    assert cols == ["make_canon", "make_leica", "make_other", "make_missing"]  # tie: a-z
    assert (df[cols].sum(axis=1) == 1).all()
    assert list(df["photo_id"]) == ["p6", "p1", "p2", "p3", "p4", "p5"]
    by = df.set_index("photo_id")
    assert by.loc["p2", "make_canon"] == 1  # " canon " -> "canon"
    assert by.loc["p5", "make_missing"] == 1  # blank -> missing
    assert by.loc["p3", "make_other"] == 1  # sony lost the tie to leica
    assert by.loc["p2", "portrait"] == 1 and by.loc["p3", "portrait"] == 0  # square
    assert by.loc["p1", "log_megapixels"] == pytest.approx(np.log(12.0))
    assert by.loc["p2", "featured"] == 0 and np.isnan(by.loc["p5", "featured"])
    assert not any("submitted" in c or "year" in c for c in df.columns)


def test_file_features_missing_photo():
    with pytest.raises(ValueError, match="missing"):
        file_features(photos_table(), ["p1", "zzz"])


# --- prediction --------------------------------------------------------------------------------


def synthetic(n=600, p=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    return X, rng


def test_exact_linear_target_r2_near_one():
    X, _ = synthetic()
    y = X @ np.arange(1, 9) + 3.0
    res = ep.cv_evaluate("ridge", X, y).iloc[0]
    assert res["r2"] > 0.999
    assert abs(res["r2_shuffled"]) < 0.05


def test_hgb_learns_a_step_function():
    X, _ = synthetic(n=3000, p=3)
    res = ep.cv_evaluate("hgb", X, (X[:, 0] > 0).astype(float) * 4).iloc[0]
    assert res["r2"] > 0.95
    # trees overfit a shuffled target a little, so R^2 can be slightly negative
    assert abs(res["r2_shuffled"]) < 0.1


def test_shuffled_control_near_zero_when_signal_exists():
    X, rng = synthetic(n=1000)
    y = X[:, 0] * 2 + rng.standard_normal(1000)
    res = ep.cv_evaluate("ridge", X, y).iloc[0]
    assert res["r2"] > 0.7
    assert abs(res["r2_shuffled"]) < 0.03


def test_noise_target_r2_near_zero():
    X, rng = synthetic(n=1000)
    res = ep.cv_evaluate("ridge", X, rng.standard_normal(1000)).iloc[0]
    assert abs(res["r2"]) < 0.03 and abs(res["r2_shuffled"]) < 0.03


def test_multi_target_ridge_matches_single_target():
    X, rng = synthetic()
    Y = np.column_stack([X[:, 0] + rng.standard_normal(600),
                         X[:, 1] * 5 + 10 * rng.standard_normal(600)])
    multi = ep.cv_evaluate("ridge", X, Y)
    for t in range(2):
        single = ep.cv_evaluate("ridge", X, Y[:, t]).iloc[0]
        assert multi.loc[t, "r2"] == pytest.approx(single["r2"], abs=1e-10)
        assert multi.loc[t, "r2_shuffled"] == pytest.approx(single["r2_shuffled"], abs=1e-10)


@pytest.mark.parametrize("best,base,label", [
    (0.04, 0.10, ep.INVISIBLE), (0.05, 0.10, ep.PARTLY), (0.09, 0.10, ep.PARTLY),
    (0.10, 0.10, ep.VISIBLE), (0.30, 0.10, ep.VISIBLE), (0.30, 0.0, ep.UNDEFINED),
])
def test_era_label_rule(best, base, label):
    assert ep.era_label(best, base) == label


def test_decimal_year():
    y = ep.decimal_year(["2018-01-01 00:00:00", "2018-07-02 12:00:00.5",
                         "2020-12-31 23:59:59", None])
    assert y[0] == pytest.approx(2018.0)
    assert y[1] == pytest.approx(2018.5, abs=1e-3)
    assert 2020.99 < y[2] < 2021.0
    assert np.isnan(y[3])


# --- post-hoc follow-up helpers and merged camera makes ------------------------------


def test_merged_makes_combine_spellings():
    photos = pd.DataFrame({
        "photo_id": ["a", "b", "c", "d", "e", "f"],
        "photo_width": ["10"] * 6, "photo_height": ["10"] * 6, "photo_featured": ["t"] * 6,
        "exif_camera_make": ["NIKON CORPORATION", "Nikon", "Olympus Imaging Corp.",
                             "OLYMPUS CORPORATION", "Fuji Photo Film Co., Ltd.", "FUJIFILM"],
    })
    ids = list(photos["photo_id"])
    merged = file_features(photos, ids, merge_makes=True)
    assert make_columns(merged) == ["make_fujifilm", "make_nikon", "make_olympus",
                                    "make_other", "make_missing"]
    assert (merged[make_columns(merged)].sum(axis=1) == 1).all()
    assert merged["make_nikon"].sum() == 2 and merged["make_olympus"].sum() == 2
    # default is unchanged: no merging
    assert "make_nikon_corporation" in make_columns(file_features(photos, ids))


def test_year_quarter_and_one_hot():
    from src.exploratory.era_posthoc import one_hot, year_quarter

    yq = year_quarter(["2019-01-15 10:00:00", "2019-07-01 00:00:00.5",
                       "2018-12-31 23:59:59", None])
    assert list(yq) == ["2019Q1", "2019Q3", "2018Q4", None]
    X, cats = one_hot(yq)
    assert cats == ["2018Q4", "2019Q1", "2019Q3"]
    assert np.array_equal(X[:3], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert np.isnan(X[3]).all()


def test_keyword_collections_whole_word():
    from src.exploratory.era_posthoc import keyword_collections

    titles = ["New photos", "newborn", "renew", "NEW", "brand-new", "feed", "feedback", None]
    assert keyword_collections(titles, "new").tolist() == [True, False, False, True, True,
                                                          False, False, False]
    assert keyword_collections(titles, "feed").tolist() == [False] * 5 + [True, False, False]


def test_top_loadings_and_extremes():
    from src.exploratory.era_posthoc import extreme_photo_median, top_loadings

    t = top_loadings(np.array([0.5, -0.9, 0.1, -0.2, 0.7]), [" a", "b", "c", "d", "e"],
                     [5, 6, 7, 8, 9], n=2)
    assert list(t[t.side == "positive"]["title"]) == ["e", "a"]
    assert list(t[t.side == "negative"]["title"]) == ["b", "d"]
    assert list(t[t.side == "negative"]["size"]) == [6, 8]
    scores = np.arange(10, dtype=float)
    years = np.array([2015, 2015, 2016, 9, 9, 9, 9, 2020, 2021, 2021], dtype=float)
    e = extreme_photo_median(scores, years, n=3)
    assert e == {"high": 2021.0, "low": 2015.0, "n": 3}
