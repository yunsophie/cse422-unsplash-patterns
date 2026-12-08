"""Clustering photos on their component scores, and describing the clusters.

Pipeline role: used by scripts/06_cluster.py (and the cluster labels it saves
are the input of scripts/07_visual_test.py). Imports from scores.py,
stability.py, gallery.py and src/decompose/base.py.

Features and clustering
  cluster_features   first m non-trivial photo scores, each photo's row scaled
                     to unit length (row normalization makes the degree
                     adjustment irrelevant: it scales whole rows)
  kmeans_labels      k-means (fixed seed, n_init restarts); clusters are
                     renumbered by size, 0 = largest
  split_half_ari     cluster stability: for each random split of the
                     collections into halves (photos present in both kept),
                     refit the decomposition and k-means on each half and
                     compare the two clusterings of the shared photos with the
                     adjusted Rand index (ARI)
  stability_summary  mean / s.d. / min ARI per K
  choose_k           the K with the highest mean ARI; if another K is within
                     ``tol`` of it, the smallest such K

Describing clusters
  collection_shares  for each collection, the fraction of its photos in each
                     cluster; each collection belongs to its plurality cluster
  title_words        lowercase words of a title: letters only, simple plurals
                     merged (trailing "s" removed, not "ss"), words under 3
                     letters and common English stop words (scikit-learn's
                     list) dropped
  top_title_words    most common words in the titles of each cluster's
                     collections (each title counted once per word)
  top_collections    the collections most concentrated in each cluster
  keyword_coherence  mean Jaccard similarity of the keyword sets of random
                     photo pairs within a cluster, divided by the same for
                     random groups of the same size from all photos
  central_photos     the photos closest to each cluster's center
  cluster_gallery_html  page with the central photos and top words per cluster
"""

from __future__ import annotations

import re
from collections import Counter
from html import escape

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import adjusted_rand_score

from src.analysis.gallery import safe_url, thumbnail_url
from src.analysis.scores import row_normalized
from src.analysis.stability import split_half
from src.decompose.base import Decomposition

#: Common English stop words (scikit-learn's list), ignored in title words.
STOP_WORDS = ENGLISH_STOP_WORDS


# --- Features and clustering --------------------------------------------------------


def cluster_features(decomp: Decomposition, m: int) -> np.ndarray:
    """First ``m`` non-trivial photo scores, each photo's row scaled to unit length."""
    if len(decomp.nontrivial(m)) < m:
        raise ValueError(f"{decomp.method} has fewer than {m} non-trivial components")
    return row_normalized(decomp.U, m, decomp.n_trivial)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters 0, 1, ... from largest to smallest (ties by old label)."""
    labels = np.asarray(labels)
    counts = np.bincount(labels)
    order = np.lexsort((np.arange(len(counts)), -counts))
    new = np.empty_like(order)
    new[order] = np.arange(len(order))
    return new[labels]


def kmeans_labels(X: np.ndarray, K: int, seed: int = 0, n_init: int = 20) -> np.ndarray:
    """k-means labels (renumbered by size) for the rows of X."""
    km = KMeans(n_clusters=K, n_init=n_init, random_state=seed)
    return relabel_by_size(km.fit_predict(X))


def split_half_ari(A: sp.spmatrix, fit, K_values, n_splits: int = 5, seed: int = 0,
                   n_init: int = 20) -> pd.DataFrame:
    """Cluster stability for each K: one row per (K, split) with the ARI.

    Each split refits the decomposition on each half once, with enough
    components for the largest K, then clusters with every K.
    """
    K_values = sorted(set(int(K) for K in K_values))
    rows = []
    for t in range(n_splits):
        A1, A2, info = split_half(A, np.random.default_rng(seed + t))
        k = max(K_values) + 1  # K - 1 non-trivial components, plus room for a trivial one
        d1, d2 = fit(A1, k, seed), fit(A2, k, seed)
        for K in K_values:
            l1 = kmeans_labels(cluster_features(d1, K - 1), K, seed, n_init)
            l2 = kmeans_labels(cluster_features(d2, K - 1), K, seed, n_init)
            rows.append({"K": K, "split": t, "ari": float(adjusted_rand_score(l1, l2)),
                         "photos_compared": info["photos_kept"]})
    return pd.DataFrame(rows)


def stability_summary(per_split: pd.DataFrame) -> pd.DataFrame:
    """Mean, s.d. and min ARI over splits, per K."""
    g = per_split.groupby("K")["ari"]
    return pd.DataFrame({"mean_ari": g.mean(), "sd_ari": g.std(ddof=1),
                         "min_ari": g.min(), "n_splits": g.size()}).reset_index()


def choose_k(summary: pd.DataFrame, tol: float = 0.02) -> int:
    """K with the highest mean ARI; the smallest K within ``tol`` of the best wins."""
    best = summary["mean_ari"].max()
    return int(summary.loc[summary["mean_ari"] >= best - tol, "K"].min())


# --- Describing clusters ------------------------------------------------------------


def collection_shares(A: sp.spmatrix, labels: np.ndarray, K: int) -> np.ndarray:
    """(n_collections, K) fraction of each collection's photos in each cluster."""
    A = sp.csr_matrix(A)
    onehot = sp.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)),
                           shape=(len(labels), K))
    counts = np.asarray((A.T @ onehot).todense())
    sizes = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, sizes, out=np.zeros_like(counts), where=sizes > 0)


def title_words(title) -> list[str]:
    """Normalized words of one title (see the module docstring), without repeats."""
    words = []
    for w in re.findall(r"[^\W\d_]+", str(title).lower()):
        if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        if len(w) >= 3 and w not in STOP_WORDS and w not in words:
            words.append(w)
    return words


def top_title_words(titles, collection_cluster: np.ndarray, K: int, n: int = 10):
    """For each cluster, the n most common (word, count) among its collections' titles."""
    counters = [Counter() for _ in range(K)]
    for title, c in zip(titles, collection_cluster):
        counters[c].update(title_words(title))
    return [c.most_common(n) for c in counters]


def top_collections(shares: np.ndarray, sizes: np.ndarray, titles, n: int = 5):
    """For each cluster, the n collections with the largest share of photos in it
    (ties broken by size). Returns lists of (title, share, size)."""
    out = []
    for c in range(shares.shape[1]):
        order = np.lexsort((-sizes, -shares[:, c]))[:n]
        out.append([(str(titles[j]), float(shares[j, c]), int(sizes[j])) for j in order])
    return out


def jaccard(a: frozenset, b: frozenset) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def mean_pair_jaccard(sets, idx: np.ndarray, n_pairs: int, rng: np.random.Generator) -> float:
    """Mean Jaccard similarity of n_pairs random pairs of different photos from idx."""
    idx = np.asarray(idx)
    if len(idx) < 2:
        return float("nan")
    i = rng.integers(0, len(idx), n_pairs)
    j = rng.integers(0, len(idx) - 1, n_pairs)
    j[j >= i] += 1
    return float(np.mean([jaccard(sets[idx[a]], sets[idx[b]]) for a, b in zip(i, j)]))


def keyword_coherence(sets, labels: np.ndarray, K: int, n_pairs: int = 2000,
                      n_baseline: int = 5, seed: int = 0) -> pd.DataFrame:
    """Per cluster: mean keyword Jaccard within the cluster, the same for random
    groups of the same size from all photos (averaged over n_baseline groups),
    and their ratio (> 1 means the cluster's photos share more keywords)."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    rows = []
    for c in range(K):
        members = np.flatnonzero(labels == c)
        within = mean_pair_jaccard(sets, members, n_pairs, rng)
        base = np.mean([mean_pair_jaccard(sets, rng.choice(n, len(members), replace=False),
                                          n_pairs, rng) for _ in range(n_baseline)])
        rows.append({"cluster": c, "keyword_jaccard": within, "baseline_jaccard": float(base),
                     "coherence_ratio": within / base if base > 0 else float("nan")})
    return pd.DataFrame(rows)


def central_photos(X: np.ndarray, labels: np.ndarray, K: int, n: int = 20) -> list[np.ndarray]:
    """Row indices of the n photos closest (cosine) to each cluster's mean direction."""
    out = []
    for c in range(K):
        members = np.flatnonzero(labels == c)
        center = X[members].mean(axis=0)
        center /= np.linalg.norm(center) or 1.0
        out.append(members[np.argsort(-(X[members] @ center))[:n]])
    return out


def describe_clusters(A: sp.spmatrix, labels: np.ndarray, K: int, collection_titles,
                      photo_counts: np.ndarray, keyword_sets_, n_words: int = 10,
                      n_collections: int = 5, n_pairs: int = 2000, n_baseline: int = 5,
                      seed: int = 0) -> pd.DataFrame:
    """One row per cluster: size, median collection count, top title words,
    most concentrated collections, and keyword coherence."""
    shares = collection_shares(A, labels, K)
    sizes = np.asarray(sp.csr_matrix(A).sum(axis=0)).ravel().astype(int)
    words = top_title_words(collection_titles, shares.argmax(axis=1), K, n_words)
    colls = top_collections(shares, sizes, collection_titles, n_collections)
    coherence = keyword_coherence(keyword_sets_, labels, K, n_pairs, n_baseline, seed)
    rows = []
    for c in range(K):
        members = labels == c
        rows.append({
            "cluster": c,
            "n_photos": int(members.sum()),
            "median_collections": float(np.median(photo_counts[members])),
            "n_collections_assigned": int((shares.argmax(axis=1) == c).sum()),
            "top_words": ", ".join(w for w, _ in words[c]),
            "top_words_counts": "; ".join(f"{w} ({k})" for w, k in words[c]),
            "top_collections": "; ".join(f"{t.strip()} ({s:.0%} of {n})" for t, s, n in colls[c]),
        })
    return pd.DataFrame(rows).merge(coherence, on="cluster")


def _thumbnail(row: pd.Series) -> str:
    """Escaped <img> (linked to the Unsplash page when there is an http(s) link)."""
    photo_id = str(row["photo_id"])
    alt = row.get("ai_description") or row.get("photo_description") or photo_id
    img = (f"<img src=\"{escape(thumbnail_url(row.get('photo_image_url')), quote=True)}\" "
           f"alt=\"{escape(str(alt), quote=True)}\" title=\"{escape(photo_id, quote=True)}\" "
           "height=\"110\" loading=\"lazy\">")
    link = safe_url(row.get("photo_url"))
    return f"<a href=\"{escape(link, quote=True)}\">{img}</a>" if link else img


def cluster_gallery_html(method: str, table: pd.DataFrame, central: list[np.ndarray],
                         photos: pd.DataFrame, heading: str = "") -> str:
    """HTML page: per cluster, its top title words and its most central photos.

    All text from the data is HTML-escaped (titles, words, alt text, URLs).
    """
    parts = ["<!DOCTYPE html>", "<html><head><meta charset=\"utf-8\">",
             f"<title>{escape(method)} clusters</title>",
             "<style>body{font-family:sans-serif;margin:24px;max-width:1400px}"
             "img{margin:2px;border-radius:3px}h2{margin-top:32px}</style>",
             "</head><body>", f"<h1>{escape(method)}: clusters</h1>"]
    if heading:
        parts.append(f"<p>{escape(heading)}</p>")
    for _, row in table.iterrows():
        c = int(row["cluster"])
        parts.append(f"<h2>Cluster {c} &mdash; {int(row['n_photos']):,} photos, median "
                     f"{row['median_collections']:.0f} collections per photo</h2>")
        parts.append(f"<p><b>Top title words:</b> {escape(str(row['top_words_counts']))}</p>")
        parts.append(f"<p><b>Most concentrated collections:</b> "
                     f"{escape(str(row['top_collections']))}</p>")
        imgs = "".join(_thumbnail(photos.iloc[i]) for i in central[c])
        parts.append(f"<p>{imgs}</p>")
    parts.append("</body></html>")
    return "\n".join(parts)
