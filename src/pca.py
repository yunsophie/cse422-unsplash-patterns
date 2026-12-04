"""
CSE 422 final project -- PCA part (Emilie).

What this script does, start to finish:
  1. Load which photo was saved in which collection (Unsplash Lite data).
  2. Clean the data, as we agreed:
       - drop Unsplash's editorial "topics" (keep only collections made by users)
       - drop tiny collections and rarely saved photos
       - keep only the largest connected component
       - normalize so popular photos do not dominate
  3. Run PCA on the photo x collection matrix to find the main patterns
     in which photos people save together.
  4. Save the results: a chart, a photo gallery per pattern, the PCA scores,
     and a check of how stable each pattern is.

How to run it (from the repo root):
    conda activate cse422
    python src/pca.py

Input:  collections.tsv* and photos.tsv*, anywhere inside data/
Output: results/pca/
    scree.png          how much of the data each PCA pattern explains
    patterns.html      top/bottom photos + collection titles per pattern (open in a browser)
    photo_scores.npy   one row per photo, one column per pattern: each photo's PCA score
    photo_ids.txt      which photo each row of photo_scores.npy is
    stability.txt      how stable each pattern is across random halves of the collections
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds, LinearOperator
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")  # draw charts straight to files, without opening a window
import matplotlib.pyplot as plt


def read_tsv(folder, prefix):
    """Load one of the Unsplash data tables as a pandas DataFrame.

    Unsplash ships each table as tab-separated files named like
    'collections.tsv000' (big tables can be split into .tsv000, .tsv001, ...).
    This finds every file starting with `prefix` anywhere inside `folder`
    and glues them together into one table.

    Example: read_tsv("data", "collections") -> one row per (photo, collection) save.
    """
    files = sorted(glob.glob(os.path.join(folder, "**", prefix + ".tsv*"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no {prefix}.tsv* in {folder}")
    return pd.concat([pd.read_csv(f, sep="\t", header=0) for f in files], ignore_index=True)


def filter_pairs(df, min_photos_per_coll, min_colls_per_photo):
    """Cleaning step: remove collections and photos with too little data.

    - A collection with only 1-4 photos tells us almost nothing about which
      photos "go together", so we drop collections below `min_photos_per_coll`.
    - A photo saved in only 1 collection can't be related to other photos'
      patterns, so we drop photos below `min_colls_per_photo`.

    Removing photos can make some collections small again (and the other way
    round), so we repeat both filters until nothing changes any more.

    `df` has one row per (photo_id, collection_id) pair; returns the same,
    just with fewer rows.
    """
    while True:
        n = len(df)
        # how many photos each row's collection has -> keep big enough collections
        cs = df.groupby("collection_id")["photo_id"].transform("size")
        df = df[cs >= min_photos_per_coll]
        # how many collections each row's photo is in -> keep photos saved often enough
        ps = df.groupby("photo_id")["collection_id"].transform("size")
        df = df[ps >= min_colls_per_photo]
        if len(df) == n:  # nothing was removed this round -> done
            return df


def largest_component(df):
    """Cleaning step: keep only the largest connected component.

    Think of the data as a graph (a network):
      - every photo is a dot, and every collection is a dot
      - draw a line between a photo and a collection if the photo is saved in it
    Two photos are "connected" if you can walk from one to the other along
    lines (photo -> collection -> photo -> ...). A "connected component" is a
    group where everything is connected to everything else in this way.

    A small group that is cut off from the rest shares no collections with it,
    so PCA can't relate it to the other photos and it could create its own
    separate patterns. We keep only the biggest group.

    Returns the rows of `df` that belong to the largest component.
    """
    # give every photo and every collection a number 0, 1, 2, ...
    p = df["photo_id"].astype("category")
    c = df["collection_id"].astype("category")
    n_p, n_c = len(p.cat.categories), len(c.cat.categories)

    # B[i, j] = 1 if photo i is in collection j
    B = sp.csr_matrix((np.ones(len(df)), (p.cat.codes, c.cat.codes)), shape=(n_p, n_c))
    # turn it into one graph where the first n_p nodes are photos and the rest are collections
    G = sp.bmat([[None, B], [B.T, None]])

    # label every node with the number of the component it belongs to
    n_comp, labels = connected_components(G, directed=False)
    sizes = np.bincount(labels)          # how many nodes each component has
    keep = labels == sizes.argmax()      # True for nodes in the biggest component

    keep_p = set(p.cat.categories[keep[:n_p]])   # photos to keep
    keep_c = set(c.cat.categories[keep[n_p:]])   # collections to keep
    print(f"connected components: {n_comp}; largest has {keep[:n_p].sum()} photos, "
          f"{keep[n_p:].sum()} collections")
    return df[df["photo_id"].isin(keep_p) & df["collection_id"].isin(keep_c)]


def build_matrix(df, photo_ids, coll_ids):
    """Build the photo x collection matrix A.

    A has one row per photo (in the order of `photo_ids`) and one column per
    collection (in the order of `coll_ids`).
    A[i, j] = 1 if photo i is saved in collection j, otherwise 0.

    Almost all entries are 0, so A is stored as a *sparse* matrix: only the
    positions of the 1s are kept in memory, not all the 0s.
    """
    r = pd.Index(photo_ids).get_indexer(df["photo_id"])       # row number of each pair
    c = pd.Index(coll_ids).get_indexer(df["collection_id"])   # column number of each pair
    A = sp.csr_matrix((np.ones(len(df)), (r, c)), shape=(len(photo_ids), len(coll_ids)))
    A.data[:] = 1.0  # a photo saved twice in the same collection still counts once
    return A


def normalize(A):
    """Cleaning step: stop popular photos and huge collections from dominating.

    Some photos are in thousands of collections while most are in ~30. Without
    this step, PCA's top patterns would mostly just be "the famous photos".

    Each entry is divided by
        sqrt(number of collections the photo is in) * sqrt(number of photos in the collection)
    so every photo and every collection counts more equally. (This is the same
    normalization spectral clustering uses.)
    """
    dr = np.asarray(A.sum(axis=1)).ravel()  # per photo: how many collections it's in
    dc = np.asarray(A.sum(axis=0)).ravel()  # per collection: how many photos it has
    dr[dr == 0] = 1  # avoid dividing by zero for empty rows/columns
    dc[dc == 0] = 1
    return sp.diags(1 / np.sqrt(dr)) @ A @ sp.diags(1 / np.sqrt(dc))


def centered(M):
    """The centering step of PCA, done without running out of memory.

    PCA = (1) subtract each column's average from the matrix ("centering"),
          (2) find the top directions of the result with SVD.

    Problem: subtracting the average puts a non-zero number in every entry, so
    the sparse matrix becomes a full 24,500 x 110,000 matrix (~20 GB).

    Trick: the SVD routine never needs the matrix itself, only the result of
    "matrix times a vector". For the centered matrix (M - average) that is
        (M - average) x  =  M x  -  (average . x)
    which uses only the small sparse M and one short vector of averages.
    So we hand SVD a "LinearOperator": an object that knows how to multiply
    by the centered matrix, without ever building it.

    Returns:
      op    -- the centered matrix as a LinearOperator (to give to top_svd)
      total -- the total variance of the centered matrix (sum of all squared
               entries), used to say what share each pattern explains
    """
    m, n = M.shape
    mu = np.asarray(M.mean(axis=0)).ravel()  # average of each column (each collection)
    ones = np.ones(m)
    op = LinearOperator(
        (m, n), dtype=float,
        # (M - 1 mu^T) x  = M x - 1 (mu . x)
        matvec=lambda x: M @ np.ravel(x) - ones * (mu @ np.ravel(x)),
        # (M - 1 mu^T)^T y = M^T y - mu (sum of y)
        rmatvec=lambda y: M.T @ np.ravel(y) - mu * np.ravel(y).sum(),
    )
    # sum of squares after centering = sum of squares before - m * (sum of squared averages)
    total = (M.data ** 2).sum() - m * (mu ** 2).sum()
    return op, total


def top_svd(M, k):
    """Find the top-k patterns of a matrix with (truncated) SVD.

    Each pattern j comes as three things:
      U[:, j]  -- one score per photo: how strongly each photo belongs to the pattern
      s[j]     -- the singular value: how strong the pattern is
      Vt[j]    -- one score per collection: how strongly each collection belongs to it

    For PCA we call this on the centered matrix, so these are the PCA directions.

    Two clean-ups after computing:
      - svds returns the patterns weakest-first, so we flip them to strongest-first.
      - A pattern and its exact opposite (all signs flipped) are equally valid,
        so the sign is random. We fix it so the largest photo score is positive,
        which makes the results the same every time you run the script.
    """
    U, s, Vt = svds(M, k=k)
    order = np.argsort(-s)  # strongest first
    U, s, Vt = U[:, order], s[order], Vt[order]
    signs = np.sign(U[np.abs(U).argmax(axis=0), range(k)])
    return U * signs, s, Vt * signs[:, None]


def stability(df, photo_ids, k, n_check, seed=0):
    """Check: are the patterns real, or just noise?

    1. Split the collections randomly into two halves.
    2. Run the same PCA (normalize -> center -> SVD) on each half.
    3. For each of the top `n_check` patterns from half 1, find the most similar
       pattern from half 2, comparing the photo scores with |cosine similarity|
       (1 = exactly the same pattern, ~0 = unrelated). We use the absolute value
       because a pattern and its sign-flipped version are the same pattern.

    A real pattern shows up again in both halves (score close to 1).
    A noise pattern doesn't (score close to 0).

    Returns one similarity score per checked pattern.
    """
    rng = np.random.default_rng(seed)
    colls = df["collection_id"].unique()
    half = set(rng.choice(colls, size=len(colls) // 2, replace=False))
    res = []
    for part in (df[df["collection_id"].isin(half)], df[~df["collection_id"].isin(half)]):
        ci = part["collection_id"].unique()
        Mh = normalize(build_matrix(part, photo_ids, ci))   # same photos (rows), half the collections
        U, _, _ = top_svd(centered(Mh)[0], k)
        U /= np.linalg.norm(U, axis=0, keepdims=True) + 1e-12  # unit length, so dot product = cosine
        res.append(U)
    sim = np.abs(res[0].T @ res[1])   # sim[a, b] = similarity of pattern a (half 1) and b (half 2)
    return sim[:n_check].max(axis=1)  # best match for each of the top patterns


def main():
    """Run the whole pipeline: load -> clean -> PCA -> save results."""

    # ---- settings you can change from the command line ----------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with the Unsplash files")
    ap.add_argument("--k", type=int, default=50, help="how many PCA patterns to compute")
    ap.add_argument("--show", type=int, default=20, help="how many patterns to show in patterns.html")
    ap.add_argument("--min-photos-per-coll", type=int, default=5)
    ap.add_argument("--min-colls-per-photo", type=int, default=2)
    ap.add_argument("--all-components", action="store_true",
                    help="skip pruning to the largest connected component")
    ap.add_argument("--out", default="results/pca", help="where to save the results")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)

    # ---- 1. load and clean the data -----------------------------------------
    raw = read_tsv(args.data, "collections")
    # drop Unsplash's own editorial "topics": we only want collections made by users
    if "collection_type" in raw.columns:
        raw = raw[raw["collection_type"] == "collection"]
    raw = raw[["photo_id", "collection_id", "collection_title"]].dropna(subset=["photo_id", "collection_id"])
    # remember each collection's title, for describing the patterns later
    titles = raw.drop_duplicates("collection_id").set_index("collection_id")["collection_title"]
    # drop tiny collections and rarely saved photos
    df = filter_pairs(raw.drop_duplicates(["photo_id", "collection_id"]),
                      args.min_photos_per_coll, args.min_colls_per_photo)
    # keep only the largest connected component
    if not args.all_components:
        df = largest_component(df)

    # ---- 2. build and normalize the matrix ----------------------------------
    photo_ids = np.sort(df["photo_id"].unique())       # row order
    coll_ids = np.sort(df["collection_id"].unique())   # column order
    A = build_matrix(df, photo_ids, coll_ids)
    print(f"raw pairs: {len(raw)},  after filtering: {A.nnz}")
    print(f"matrix: {A.shape[0]} photos x {A.shape[1]} collections, "
          f"{100 * A.nnz / (A.shape[0] * A.shape[1]):.3f}% nonzero")
    M = normalize(A)
    k = min(args.k, min(M.shape) - 1)

    # ---- 3. PCA -------------------------------------------------------------
    # center (subtract each collection's average), then take the top-k SVD directions
    op, total = centered(M)
    U, s, Vt = top_svd(op, k)
    # share of the total variance each pattern explains = s^2 / total
    frac = s ** 2 / total
    print("share of variance explained by top 10 patterns:", np.round(frac[:10], 4))

    # scree plot: one dot per pattern, showing how much it explains
    plt.figure(figsize=(6, 3.5))
    plt.plot(np.arange(1, k + 1), frac, "o-", ms=3)
    plt.xlabel("pattern number"); plt.ylabel("share of total variance")
    plt.title("How much each PCA pattern explains"); plt.tight_layout()
    plt.savefig(os.path.join(out, "scree.png"), dpi=150)

    # each photo's PCA score per pattern (= U * s); input for the feature tests
    scores = U * s
    np.save(os.path.join(out, "photo_scores.npy"), scores)
    np.savetxt(os.path.join(out, "photo_ids.txt"), photo_ids, fmt="%s")

    # ---- 4. describe the patterns: an HTML page with photos + titles --------
    try:
        photos = read_tsv(args.data, "photos").set_index("photo_id")
        url = photos["photo_image_url"]  # link to each photo's image
    except Exception:
        url = pd.Series(dtype=str)       # no photos table -> page without images
    html = ["<html><body style='font-family:sans-serif'>"]
    for j in range(min(args.show, k)):
        html.append(f"<h2>Pattern {j + 1} &mdash; explains {100 * frac[j]:.2f}%</h2>")
        # the 10 collections with the highest and lowest scores for this pattern
        top_c = np.argsort(-Vt[j])[:10]
        bot_c = np.argsort(Vt[j])[:10]
        html.append("<p><b>High-score collections:</b> " +
                    "; ".join(str(titles.get(coll_ids[i], "?")) for i in top_c) + "</p>")
        html.append("<p><b>Low-score collections:</b> " +
                    "; ".join(str(titles.get(coll_ids[i], "?")) for i in bot_c) + "</p>")
        # the 12 photos with the highest and lowest scores, shown as small images
        for label, idx in (("High", np.argsort(-U[:, j])[:12]), ("Low", np.argsort(U[:, j])[:12])):
            imgs = "".join(f"<img src='{url.get(photo_ids[i], '')}?w=160' height=110 style='margin:2px'>"
                           for i in idx)
            html.append(f"<p><b>{label}-score photos:</b><br>{imgs}</p>")
    html.append("</body></html>")
    with open(os.path.join(out, "patterns.html"), "w") as f:
        f.write("\n".join(html))

    # ---- 5. stability check: average over 3 different random splits ---------
    n_check = min(20, k)
    stab = np.mean([stability(df, photo_ids, k, n_check, seed=t) for t in range(3)], axis=0)
    with open(os.path.join(out, "stability.txt"), "w") as f:
        f.write("pattern  best |cosine| match between random halves (1 = identical, ~0 = unrelated)\n")
        for j, v in enumerate(stab):
            f.write(f"{j + 1:7d}  {v:.3f}\n")
    print("stability of top patterns:", np.round(stab, 2))
    print(f"done -> see {out}/")


if __name__ == "__main__":
    main()
