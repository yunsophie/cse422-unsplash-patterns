"""Stage 4: feature tests -- what explains each pattern?

Pipeline role: used by scripts/04_features.py. Imports degree_adjusted from
scores.py (through the script) and the column names from src/data.py.

The question: a pattern says which photos people save together. Can we
predict a photo's score on that pattern from something we know about the
photo itself? If a kind of feature predicts the pattern well, that kind of
information is what the pattern is about.

  Feature sets (each is a matrix with one row per photo, in matrix row order):

    popularity     log number of collections, views and downloads  (control:
                   how much is "just popularity"?)
    colors         dominant colors: coverage-weighted mean RGB and how much
                   of the photo each named color covers  (low-level visual)
    ai_text        the AI-written description and the AI-tagged keywords.
                   Both are made by image-recognition models from the
                   pixels, so they describe what is IN the image  (visual)
    user_text      the photographer's own description and the keywords that
                   people (photographers, users) suggested  (human text)
    photographer   which photographer took the photo (one-hot)
    location       country and city where the photo was taken (one-hot)
    clip           CLIP image embeddings, if scripts/05_embed_clip.py has been run
                   (visual)
    all            every available set side by side

  The test (cross_validated_r2):

    For each pattern, ridge regression predicts every photo's degree-adjusted
    score from one feature set. (Wide sparse sets -- words, photographers,
    places -- are first shrunk to their 300 main directions with truncated
    SVD, fitted on the training photos only.) Photos are split into 5 folds; each fold is
    predicted by a model trained on the other 4, so every prediction is for a
    photo the model has never seen. The ridge penalty (alpha) is chosen
    inside the training folds only. R^2 compares the held-out predictions
    with the real scores:

        R^2 = 1 - sum (y - prediction)^2 / sum (y - mean y)^2

    1 = predicted perfectly, 0 = no better than always guessing the mean,
    below 0 = worse than guessing the mean.

Building blocks:

  load_keywords, load_colors, load_raw_photos   read the raw Unsplash tables
  text_matrix                                   TF-IDF bag of words
  one_hot                                       one column per category
  build_feature_sets                            all feature sets above
  cross_validated_r2                            the ridge + R^2 test
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import KFold

from src.data import PHOTO, find_files, read_tsv

#: Ridge penalties tried for each pattern (chosen inside the training folds).
ALPHAS = tuple(10.0 ** np.arange(-1, 7))  # 0.1 ... 1,000,000

#: Which feature sets count as visual, human text, or other (for reports).
FEATURE_KIND = {
    "popularity": "control",
    "colors": "visual",
    "ai_text": "visual",
    "clip": "visual",
    "user_text": "human text",
    "photographer": "other",
    "location": "other",
    "all": "combined",
}


# ---------------------------------------------------------------------------
# Reading the raw tables
# ---------------------------------------------------------------------------

def load_keywords(raw_dir: str | Path) -> pd.DataFrame:
    """Keyword table: one row per (photo_id, keyword).

    ``suggested_by_user == "t"`` means a person suggested the keyword;
    otherwise an image-recognition model tagged it. Returns an empty table
    if there is no keywords file.
    """
    try:
        files = find_files(raw_dir, "keywords")
    except FileNotFoundError:
        return pd.DataFrame(columns=[PHOTO, "keyword", "suggested_by_user"])
    return read_tsv(files, [PHOTO, "keyword", "suggested_by_user"]).fillna("")


def load_colors(raw_dir: str | Path) -> pd.DataFrame | None:
    """Color table: one row per (photo_id, dominant color), with RGB and coverage.

    Returns None if there is no colors file.
    """
    try:
        files = find_files(raw_dir, "colors")
    except FileNotFoundError:
        return None
    df = read_tsv(files, [PHOTO, "red", "green", "blue", "keyword", "coverage"])
    for col in ("red", "green", "blue", "coverage"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["red", "green", "blue", "coverage"])


def load_raw_photos(raw_dir: str | Path) -> pd.DataFrame:
    """The full photos table (all columns, as strings; empty fields are "")."""
    df = read_tsv(find_files(raw_dir, "photos"), [PHOTO])
    return df.fillna("")


# ---------------------------------------------------------------------------
# Turning tables into feature matrices
# ---------------------------------------------------------------------------

def text_matrix(texts, min_df: int = 3, max_features: int = 20000) -> sp.csr_matrix:
    """TF-IDF bag of words: one row per text, one column per word (or word pair).

    A word gets a high value in a row if it appears in that text but in few
    other texts. Words used in fewer than ``min_df`` texts are dropped. An
    empty text gives a row of zeros. Returns a sparse matrix.
    """
    texts = ["" if t is None else str(t) for t in texts]
    if not any(t.strip() for t in texts):
        return sp.csr_matrix((len(texts), 0))
    vec = TfidfVectorizer(min_df=min_df, max_features=max_features, ngram_range=(1, 2),
                          sublinear_tf=True, strip_accents="unicode")
    try:
        return vec.fit_transform(texts).tocsr()
    except ValueError:  # every word is rarer than min_df
        return sp.csr_matrix((len(texts), 0))


def one_hot(values, min_count: int = 2) -> sp.csr_matrix:
    """One column per category that appears at least ``min_count`` times.

    Row i has a 1 in the column of its category. Empty values and rare
    categories (which can't help predict other photos) give a row of zeros.
    """
    s = pd.Series(["" if v is None else str(v) for v in values])
    counts = s[s != ""].value_counts()
    cats = counts.index[counts >= min_count]
    col = pd.Index(cats).get_indexer(s)
    rows = np.flatnonzero(col >= 0)
    return sp.csr_matrix((np.ones(len(rows)), (rows, col[rows])), shape=(len(s), len(cats)))


def _texts_by_photo(df: pd.DataFrame, photo_ids, text_col: str) -> list[str]:
    """Join all ``text_col`` values of each photo into one string, in ``photo_ids`` order."""
    joined = df.groupby(PHOTO)[text_col].agg(lambda s: " ".join(map(str, s)))
    return joined.reindex(pd.Index(photo_ids)).fillna("").tolist()


def popularity_features(A: sp.spmatrix, photos: pd.DataFrame, photo_ids) -> np.ndarray:
    """log(1 + count) of collections, views and downloads, for each photo."""
    p = photos.set_index(PHOTO).reindex(pd.Index(photo_ids))
    cols = [np.log1p(np.asarray(A.sum(axis=1)).ravel())]
    for name in ("stats_views", "stats_downloads"):
        if name in p.columns:
            cols.append(np.log1p(pd.to_numeric(p[name], errors="coerce").fillna(0).to_numpy()))
    return np.column_stack(cols)


def color_features(colors: pd.DataFrame, photo_ids) -> np.ndarray:
    """Dominant-color features for each photo.

    Columns: the coverage-weighted mean red, green and blue (0-1), then one
    column per named color (e.g. "darkslategray") holding how much of the
    photo that color covers. Photos with no color rows get zeros.
    """
    idx = pd.Index(photo_ids)
    c = colors[colors[PHOTO].isin(idx)].copy()
    w = c["coverage"].clip(lower=0)
    rgb = c[["red", "green", "blue"]].to_numpy(float) / 255.0
    c[["wr", "wg", "wb"]] = rgb * w.to_numpy()[:, None]
    c["w"] = w
    g = c.groupby(PHOTO)[["wr", "wg", "wb", "w"]].sum().reindex(idx).fillna(0.0)
    denom = g["w"].replace(0, 1.0).to_numpy()[:, None]
    mean_rgb = g[["wr", "wg", "wb"]].to_numpy() / denom
    names = c.pivot_table(index=PHOTO, columns="keyword", values="coverage",
                          aggfunc="sum").reindex(idx).fillna(0.0)
    return np.column_stack([mean_rgb, names.to_numpy()])


def load_clip(embeddings_dir: str | Path, photo_ids) -> np.ndarray | None:
    """CLIP embeddings from scripts/05_embed_clip.py in ``photo_ids`` order, or None if missing.

    Photos whose image failed to download (rows of NaN) get zeros.
    """
    d = Path(embeddings_dir)
    emb_file, id_file = d / "clip_vitb32.npy", d / "clip_vitb32_ids.txt"
    if not emb_file.exists() or not id_file.exists():
        return None
    E = np.load(emb_file)
    ids = id_file.read_text(encoding="utf-8").splitlines()
    pos = pd.Index(ids).get_indexer(pd.Index(photo_ids))
    out = np.zeros((len(photo_ids), E.shape[1]), dtype=float)
    ok = pos >= 0
    out[ok] = np.nan_to_num(E[pos[ok]])
    return out


def build_feature_sets(A: sp.spmatrix, photo_ids, raw_dir: str | Path,
                       embeddings_dir: str | Path | None = None) -> dict:
    """Build every available feature set. Returns {name: matrix}, rows in ``photo_ids`` order.

    Sets that can't be built (no CLIP file, no colors file, no text at all)
    are left out.
    """
    photo_ids = list(photo_ids)
    photos = load_raw_photos(raw_dir)
    p = photos.set_index(PHOTO).reindex(pd.Index(photo_ids)).fillna("")
    keywords = load_keywords(raw_dir)
    by_user = keywords["suggested_by_user"].str.lower().eq("t")

    sets = {
        "popularity": popularity_features(A, photos, photo_ids),
        "ai_text": text_matrix([
            f"{d} {k}" for d, k in zip(
                p.get("ai_description", pd.Series("", index=p.index)),
                _texts_by_photo(keywords[~by_user], photo_ids, "keyword"))]),
        "user_text": text_matrix([
            f"{d} {k}" for d, k in zip(
                p.get("photo_description", pd.Series("", index=p.index)),
                _texts_by_photo(keywords[by_user], photo_ids, "keyword"))]),
        "photographer": one_hot(p.get("photographer_username", [""] * len(photo_ids))),
        "location": sp.hstack([
            one_hot(p.get("photo_location_country", [""] * len(photo_ids))),
            one_hot(p.get("photo_location_city", [""] * len(photo_ids))),
        ]).tocsr(),
    }
    colors = load_colors(raw_dir)
    if colors is not None:
        sets["colors"] = color_features(colors, photo_ids)
    if embeddings_dir is not None:
        clip = load_clip(embeddings_dir, photo_ids)
        if clip is not None:
            sets["clip"] = clip
    sets = {k: v for k, v in sets.items() if v.shape[1] > 0}
    # "all" is kept as a list of blocks: each block is scaled / shrunk on its
    # own inside the test, so one big block can't crowd out the others
    sets["all"] = list(sets.values())
    return sets


def n_features(X) -> int:
    """Number of columns of a feature matrix or a list of blocks."""
    return sum(b.shape[1] for b in X) if isinstance(X, list) else X.shape[1]


# ---------------------------------------------------------------------------
# The test: cross-validated ridge regression
# ---------------------------------------------------------------------------

def _r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """R^2 for each column of y (2-D arrays)."""
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, 1.0)


def _scale(X_tr, X_te, clip: float = 10.0):
    """Standardize dense columns with TRAINING-fold mean and s.d., then cap at +-clip.

    A column that is almost always 0 (e.g. a rare color) has a tiny s.d., so
    one photo can get a huge value; the cap stops it from dominating.
    """
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (np.clip((X_tr - mu) / sd, -clip, clip),
            np.clip((X_te - mu) / sd, -clip, clip))


def _prepare(X, tr, te, max_dim: int):
    """Training and test rows of one feature block, ready for ridge regression.

    Wide sparse blocks (words, photographers, places) are shrunk to their
    ``max_dim`` main directions; every column is then standardized (capped);
    and the whole block is scaled to a total variance of 1. That last step
    gives every block the same overall size, so when blocks are combined
    ("all") a block with many columns doesn't automatically count for more.
    All statistics come from the training rows only.
    """
    if sp.issparse(X):
        X_tr, X_te = _reduce(X[tr], X[te], max_dim)
    else:
        X = np.asarray(X, dtype=float)
        X_tr, X_te = X[tr], X[te]
    X_tr, X_te = _scale(X_tr, X_te)
    size = np.sqrt(X_tr.var(axis=0).sum()) or 1.0
    return X_tr / size, X_te / size


def _reduce(X_tr, X_te, max_dim: int):
    """Shrink a wide sparse feature matrix to its ``max_dim`` main directions.

    Truncated SVD (the same tool as in stage 2) is fitted on the TRAINING
    rows only and then applied to the test rows, so nothing about the test
    photos leaks in. Ridge regression on these directions keeps almost all of
    what the full matrix can predict and is much faster. Matrices that are
    already narrow are only converted to dense arrays.
    """
    if X_tr.shape[1] <= max_dim:
        return (X_tr.toarray() if sp.issparse(X_tr) else X_tr,
                X_te.toarray() if sp.issparse(X_te) else X_te)
    svd = TruncatedSVD(n_components=min(max_dim, X_tr.shape[0] - 1), random_state=0)
    return svd.fit_transform(X_tr), svd.transform(X_te)


def _ridge_predictions(X_tr, Y_tr, X_te, alphas) -> np.ndarray:
    """Ridge predictions for every alpha at once: shape (n_alphas, n_test, n_targets).

    With the SVD X_tr = U S V^T (after centering), the ridge solution for
    penalty a is  coef = V diag(S / (S^2 + a)) U^T Y,  so one SVD gives the
    answer for every alpha and every target.
    """
    mx, my = X_tr.mean(axis=0), Y_tr.mean(axis=0)
    U, S, Vt = np.linalg.svd(X_tr - mx, full_matrices=False)
    UtY = U.T @ (Y_tr - my)                      # (rank, n_targets)
    XV = (X_te - mx) @ Vt.T                      # (n_test, rank)
    return np.stack([XV @ ((S / (S ** 2 + a))[:, None] * UtY) + my for a in alphas])


def _fit_predict(X_tr, Y_tr, X_te, alphas) -> np.ndarray:
    """Pick each target's alpha on a held-out 20% of the training rows, refit, predict X_te."""
    n = X_tr.shape[0]
    val = np.zeros(n, dtype=bool)
    val[np.random.default_rng(0).permutation(n)[: max(1, n // 5)]] = True
    P = _ridge_predictions(X_tr[~val], Y_tr[~val], X_tr[val], alphas)
    scores = np.array([_r2(Y_tr[val], p) for p in P])      # (n_alphas, n_targets)
    best = np.argmax(scores, axis=0)                        # best alpha for each target
    P = _ridge_predictions(X_tr, Y_tr, X_te, alphas)        # refit on all training rows
    return P[best, :, np.arange(Y_tr.shape[1])].T


def cross_validated_r2(X, Y, n_folds: int = 5, seed: int = 0,
                       alphas=ALPHAS, max_dim: int = 300) -> np.ndarray:
    """Held-out R^2 of ridge regression predicting each column of Y from X.

    ``X`` is one feature matrix (dense or sparse) or a list of blocks that are
    used together. Every photo is predicted by a model trained on the other
    folds, so the model never sees the photo it predicts. Scaling and the
    SVD shrinking use the training folds only. Returns one R^2 per column of Y.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    blocks = X if isinstance(X, list) else [X]
    blocks = [sp.csr_matrix(b) if sp.issparse(b) else np.asarray(b, dtype=float) for b in blocks]
    pred = np.zeros_like(Y)
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(Y):
        parts = [_prepare(b, tr, te, max_dim) for b in blocks]
        X_tr = np.hstack([p[0] for p in parts])
        X_te = np.hstack([p[1] for p in parts])
        pred[te] = _fit_predict(X_tr, Y[tr], X_te, alphas)
    return _r2(Y, pred)
