"""Tests for the feature tests (src/analysis/features.py and scripts/04_features.py)."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.analysis.features import (
    build_feature_sets,
    color_features,
    cross_validated_r2,
    one_hot,
    text_matrix,
)


def test_r2_high_when_target_is_linear_in_features():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 5))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0, 0.0]) + 0.1 * rng.standard_normal(400)
    assert cross_validated_r2(X, y)[0] > 0.95


def test_r2_near_zero_for_unrelated_target():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((400, 20))
    y = rng.standard_normal(400)
    assert cross_validated_r2(X, y)[0] < 0.05


def test_r2_one_value_per_target_and_works_on_sparse():
    rng = np.random.default_rng(2)
    X = sp.random(300, 50, density=0.2, random_state=3, format="csr")
    Y = np.column_stack([X @ rng.standard_normal(50), rng.standard_normal(300)])
    r2 = cross_validated_r2(X, Y)
    assert r2.shape == (2,)
    assert r2[0] > 0.8 and r2[1] < 0.1


def test_blocks_together_beat_each_block_alone():
    # y depends on a dense block AND a wide sparse block; using both should win
    rng = np.random.default_rng(4)
    dense = rng.standard_normal((500, 3))
    words = sp.random(500, 400, density=0.1, random_state=5, format="csr")
    w = np.zeros(400)
    w[:5] = 3.0  # only a few words matter, as in real text
    y = dense[:, 0] + words @ w
    r_dense = cross_validated_r2(dense, y)[0]
    r_both = cross_validated_r2([dense, words], y)[0]
    assert r_both > r_dense + 0.05


def test_rare_column_does_not_blow_up_predictions():
    # a column that is nonzero for a single photo must not make R^2 very negative
    rng = np.random.default_rng(6)
    X = np.zeros((400, 2))
    X[:, 0] = rng.standard_normal(400)
    X[7, 1] = 1.0
    y = X[:, 0] + 0.5 * rng.standard_normal(400)
    assert cross_validated_r2(X, y)[0] > 0.6


def test_text_matrix_separates_planted_words():
    texts = ["dog puppy"] * 50 + ["flower garden"] * 50
    X = text_matrix(texts, min_df=2)
    y = np.array([1.0] * 50 + [0.0] * 50)
    assert X.shape[0] == 100
    assert cross_validated_r2(X, y)[0] > 0.9


def test_text_matrix_all_empty_gives_no_columns():
    assert text_matrix(["", "  ", ""]).shape == (3, 0)


def test_one_hot_drops_rare_and_empty():
    X = one_hot(["a", "a", "b", "", "c", "c"], min_count=2).toarray()
    assert X.shape == (6, 2)              # "a" and "c" kept, "b" (once) and "" dropped
    assert X[2].sum() == 0 and X[3].sum() == 0
    assert (X.sum(axis=1) <= 1).all()


def test_color_features_follow_photo_order():
    colors = pd.DataFrame({
        "photo_id": ["p1", "p2", "p2"],
        "red": [255, 0, 0], "green": [0, 0, 0], "blue": [0, 255, 255],
        "keyword": ["red", "blue", "blue"], "coverage": [1.0, 0.5, 0.5],
    })
    X = color_features(colors, ["p2", "missing", "p1"])
    assert X.shape[0] == 3
    np.testing.assert_allclose(X[0, :3], [0, 0, 1])   # p2 is blue
    np.testing.assert_allclose(X[1], 0)                # no color rows -> zeros
    np.testing.assert_allclose(X[2, :3], [1, 0, 0])   # p1 is red


def _write_raw(tmp_path):
    """Tiny raw Unsplash folder: 4 photos with photos, keywords and colors tables."""
    ids = ["a", "b", "c", "d"]
    pd.DataFrame({
        "photo_id": ids, "photo_image_url": [f"https://images.unsplash.com/{i}" for i in ids],
        "photo_description": ["my dog", "", "my dog", "a flower"],
        "ai_description": ["a dog on grass", "a red flower", "a dog", "a flower in a garden"],
        "photographer_username": ["x", "x", "y", "z"],
        "photo_location_country": ["Sweden", "", "Sweden", "USA"],
        "photo_location_city": ["", "", "", ""],
        "stats_views": ["10", "20", "30", "40"], "stats_downloads": ["1", "2", "3", "4"],
    }).to_csv(tmp_path / "photos.tsv000", sep="\t", index=False)
    pd.DataFrame({
        "photo_id": ["a", "a", "b", "c", "d"],
        "keyword": ["dog", "pet", "flower", "dog", "flower"],
        "suggested_by_user": ["f", "t", "f", "f", "t"],
    }).to_csv(tmp_path / "keywords.tsv000", sep="\t", index=False)
    pd.DataFrame({
        "photo_id": ids, "red": [0, 255, 0, 255], "green": [255, 0, 255, 0], "blue": [0, 0, 0, 0],
        "keyword": ["green", "red", "green", "red"], "coverage": [1.0, 1.0, 1.0, 1.0],
    }).to_csv(tmp_path / "colors.tsv000", sep="\t", index=False)
    return ids


def test_build_feature_sets_rows_match_photo_ids(tmp_path):
    ids = _write_raw(tmp_path)
    A = sp.csr_matrix(np.ones((4, 3)))
    sets = build_feature_sets(A, ids, tmp_path, embeddings_dir=tmp_path / "none")
    assert "clip" not in sets                      # no embeddings file -> left out
    for name in ("popularity", "colors", "photographer", "location"):
        assert sets[name].shape[0] == 4, name
    assert isinstance(sets["all"], list) and all(b.shape[0] == 4 for b in sets["all"])
    # photographer "x" took photos a and b; y and z took one each and are dropped as rare
    assert sets["photographer"].shape[1] == 1
    np.testing.assert_allclose(sets["photographer"].toarray().ravel(), [1, 1, 0, 0])


def test_build_feature_sets_uses_clip_when_present(tmp_path):
    ids = _write_raw(tmp_path)
    emb = tmp_path / "emb"
    emb.mkdir()
    E = np.arange(8, dtype=np.float32).reshape(4, 2)
    E[1] = np.nan                                  # a failed download
    np.save(emb / "clip_vitb32.npy", E[::-1])      # stored in a different order
    (emb / "clip_vitb32_ids.txt").write_text("\n".join(ids[::-1]) + "\n")
    sets = build_feature_sets(sp.csr_matrix(np.ones((4, 3))), ids, tmp_path, emb)
    np.testing.assert_allclose(sets["clip"][0], [0, 1])
    np.testing.assert_allclose(sets["clip"][2], [4, 5])
