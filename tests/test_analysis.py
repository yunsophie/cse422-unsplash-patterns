"""Tests for stage 3: src/analysis/ (spectrum, popularity, stability, gallery).

Covers split-half stability with either method, the spectrum table and SVD
sanity checks (including a failing case), concentrated components, popularity
correlations, and HTML escaping in the gallery.
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis.gallery import gallery_html, thumbnail_url
from src.analysis.popularity import popularity_correlations
from src.analysis.spectrum import spectrum_table, svd_sanity_checks
from src.analysis.stability import split_half, split_half_stability
from src.decompose import METHODS


@pytest.mark.parametrize("method", ["svd", "pca"])
def test_stability_runs_with_either_fit(method, planted):
    A, _ = planted
    res = split_half_stability(A, METHODS[method], k=6, seed=0, n_splits=2, n_components=3)
    t = res.table
    assert len(t) == 3
    assert t["mean_best_cos"].between(0, 1 + 1e-9).all()
    first = 2  # both svd and pca skip their first (popularity) component
    assert list(t["component"]) == [first, first + 1, first + 2]
    assert len(res.splits) == 2


def test_planted_component_is_stable():
    # Two planted groups -> one non-trivial component (svd component 2), which
    # should come back in both halves. (With several equal-strength groups the
    # components have near-equal singular values, and each half can return any
    # rotation of them, so single-vector matches are lower; see stability.py.)
    from conftest import planted_matrix

    A, _ = planted_matrix(n_groups=2, photos_per=40, colls_per=30)
    res = split_half_stability(A, METHODS["svd"], k=6, seed=0, n_splits=2, n_components=1)
    assert res.table["component"].tolist() == [2]
    assert res.table["mean_best_cos"].iloc[0] > 0.9


def test_split_half_keeps_photos_in_both_halves(planted):
    A, _ = planted
    A1, A2, info = split_half(A, np.random.default_rng(0))
    assert A1.shape[0] == A2.shape[0] == info["photos_kept"]
    assert A1.shape[1] + A2.shape[1] <= A.shape[1]
    assert A1.getnnz(axis=1).min() > 0 and A2.getnnz(axis=1).min() > 0
    assert A1.getnnz(axis=0).min() > 0 and A2.getnnz(axis=0).min() > 0


def test_spectrum_and_sanity_checks(planted):
    A, _ = planted
    d = METHODS["svd"](A, 6, 0)
    t = spectrum_table(d)
    assert list(t["component"]) == [1, 2, 3, 4, 5, 6]
    assert t["gap_to_next"].iloc[0] == pytest.approx(d.s[0] - d.s[1])
    assert np.isnan(t["gap_to_next"].iloc[-1])
    assert t["trivial"].tolist() == [True] + [False] * 5
    checks = svd_sanity_checks(d, np.asarray(A.sum(axis=1)).ravel())
    assert checks["passed"]


def test_sanity_check_reports_failure(planted):
    A, _ = planted
    d = METHODS["pca"](A, 6, 0)  # PCA's top value is not 1 -> must fail, not crash
    checks = svd_sanity_checks(d, np.asarray(A.sum(axis=1)).ravel())
    assert not checks["top_singular_value_ok"] and not checks["passed"]


def test_effective_sizes_skip_trivial_and_detect_small_groups():
    # Replaces the old fringe-count test: a component concentrated on 4 photos
    # has an effective size of 4; an evenly spread one has n. (pca: no degree
    # adjustment, so U is used as is.)
    import scipy.sparse as sp

    from src.analysis.scores import effective_sizes
    from src.decompose.base import Decomposition

    n = 100
    U = np.zeros((n, 3))
    U[:, 0] = 1 / np.sqrt(n)
    U[:4, 1] = 0.5  # concentrated on 4 photos
    U[:, 2] = 1 / np.sqrt(n)  # evenly spread
    Vt = np.ones((3, 5)) / np.sqrt(5)
    d = Decomposition("pca", U, np.array([1.0, 0.5, 0.4]), Vt, n_trivial=1)
    t = effective_sizes(d, sp.csr_matrix(np.ones((n, 5))), n_components=10)
    assert list(t["component"]) == [2, 3]
    np.testing.assert_allclose(t["eff_photos"], [4, 100])
    np.testing.assert_allclose(t["eff_collections"], [5, 5])


@pytest.mark.filterwarnings("ignore:An input array is constant")
def test_popularity_correlation_detects_popularity():
    from src.decompose.base import Decomposition

    counts = np.arange(1, 51, dtype=float)
    U = np.column_stack([np.sqrt(counts), counts, -counts[::-1]])
    U /= np.linalg.norm(U, axis=0)
    d = Decomposition("pca", U, np.ones(3), np.zeros((3, 2)), n_trivial=0)
    adjusted = np.column_stack([np.ones(50), np.sqrt(counts), counts[::-1]])
    t = popularity_correlations(d, counts, n_components=3, adjusted=adjusted)
    np.testing.assert_allclose(t["spearman_raw"], [1.0, 1.0, -1.0])
    assert np.isnan(t["spearman_adjusted"][0])  # constant scores: undefined
    np.testing.assert_allclose(t["spearman_adjusted"][1:], [1.0, -1.0])


def test_gallery_escapes_titles_and_attributes():
    from src.decompose.base import Decomposition

    U = np.array([[0.8, 0.1], [0.6, -0.9], [0.0, 0.4]])
    Vt = np.array([[0.9, 0.1], [0.1, -0.9]])
    d = Decomposition("pca", U, np.array([2.0, 1.0]), Vt, n_trivial=0)
    titles = np.array(['<script>alert("x")</script>', "Rock & Roll"], dtype=object)
    photos = pd.DataFrame({
        "photo_id": ["p1", "p2", "p3"],
        "photo_url": ["https://unsplash.com/photos/p1", "javascript:alert(1)", ""],
        "photo_image_url": ['https://images.unsplash.com/a" onerror="alert(1)',
                            "https://images.unsplash.com/b?ixid=1", "ftp://bad"],
        "photo_description": ["", "", ""],
        "ai_description": ['a "quoted" <b>photo</b>', "", ""],
    })
    html = gallery_html(d, titles, photos, n_components=2, n_photos=3, n_collections=2)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Rock &amp; Roll" in html
    assert 'onerror="alert(1)' not in html and "&quot; onerror=&quot;" in html
    assert 'alt="a &quot;quoted&quot; &lt;b&gt;photo&lt;/b&gt;"' in html
    assert "javascript:" not in html  # non-http links dropped
    assert "ftp://" not in html
    assert "https://images.unsplash.com/b?ixid=1&amp;w=160" in html


def test_thumbnail_url():
    assert thumbnail_url("https://x/a") == "https://x/a?w=160"
    assert thumbnail_url("https://x/a?q=1") == "https://x/a?q=1&w=160"
    assert thumbnail_url("data:abc") == ""
    assert thumbnail_url(None) == ""
