"""
CSE 422 final project -- SVD / PCA part (steps 1, 2 and 5 of the proposal).

Usage (from the repo root, with `conda activate cse422`):
    python src/svd_patterns.py

Looks for the Unsplash Lite files collections.tsv* and photos.tsv* anywhere under data/.
Writes everything to results/svd/ (add --center for the PCA version -> results/pca/):
    scree.png              how much of the matrix each pattern explains
    patterns.html          top/bottom photos + collection titles per pattern (open in a browser)
    photo_scores.npy       photo x k matrix of pattern scores  -> hand this to the ridge/CLIP step
    photo_ids.txt          row order of photo_scores.npy
    stability.txt          how stable each pattern is across random halves of the collections
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_tsv(folder, prefix):
    files = sorted(glob.glob(os.path.join(folder, "**", prefix + ".tsv*"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no {prefix}.tsv* in {folder}")
    return pd.concat([pd.read_csv(f, sep="\t", header=0) for f in files], ignore_index=True)


def filter_pairs(df, min_photos_per_coll, min_colls_per_photo):
    """Repeatedly drop tiny collections and rarely-saved photos (the proposal's fallback)."""
    while True:
        n = len(df)
        cs = df.groupby("collection_id")["photo_id"].transform("size")
        df = df[cs >= min_photos_per_coll]
        ps = df.groupby("photo_id")["collection_id"].transform("size")
        df = df[ps >= min_colls_per_photo]
        if len(df) == n:
            return df


def build_matrix(df, photo_ids, coll_ids):
    r = pd.Index(photo_ids).get_indexer(df["photo_id"])
    c = pd.Index(coll_ids).get_indexer(df["collection_id"])
    A = sp.csr_matrix((np.ones(len(df)), (r, c)), shape=(len(photo_ids), len(coll_ids)))
    A.data[:] = 1.0  # a photo saved twice in the same collection still counts once
    return A


def normalize(A):
    """Divide by sqrt(row degree) and sqrt(column degree), so popular photos and huge
    collections do not take over the top patterns."""
    dr = np.asarray(A.sum(axis=1)).ravel()
    dc = np.asarray(A.sum(axis=0)).ravel()
    dr[dr == 0] = 1
    dc[dc == 0] = 1
    return sp.diags(1 / np.sqrt(dr)) @ A @ sp.diags(1 / np.sqrt(dc))


def top_svd(M, k):
    U, s, Vt = svds(M, k=k)
    order = np.argsort(-s)  # svds returns them smallest-first
    U, s, Vt = U[:, order], s[order], Vt[order]
    # fix the sign ambiguity: make the biggest entry of each photo vector positive
    signs = np.sign(U[np.abs(U).argmax(axis=0), range(k)])
    return U * signs, s, Vt * signs[:, None]


def stability(df, photo_ids, k, n_check, seed=0):
    """Split collections into two random halves, run SVD on each, and for each of the
    top patterns in half A find the best-matching pattern in half B (|cosine| of photo scores)."""
    rng = np.random.default_rng(seed)
    colls = df["collection_id"].unique()
    half = set(rng.choice(colls, size=len(colls) // 2, replace=False))
    res = []
    for part in (df[df["collection_id"].isin(half)], df[~df["collection_id"].isin(half)]):
        ci = part["collection_id"].unique()
        U, _, _ = top_svd(normalize(build_matrix(part, photo_ids, ci)), k)
        U /= np.linalg.norm(U, axis=0, keepdims=True) + 1e-12
        res.append(U)
    sim = np.abs(res[0].T @ res[1])  # k x k
    return sim[:n_check].max(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--show", type=int, default=20, help="how many patterns to describe")
    ap.add_argument("--min-photos-per-coll", type=int, default=5)
    ap.add_argument("--min-colls-per-photo", type=int, default=2)
    ap.add_argument("--center", action="store_true", help="PCA: subtract each collection's mean first")
    ap.add_argument("--out", default=None, help="default: results/svd, or results/pca with --center")
    args = ap.parse_args()
    out = args.out or ("results/pca" if args.center else "results/svd")
    os.makedirs(out, exist_ok=True)

    # ---- 1. the photo x collection matrix --------------------------------------
    raw = read_tsv(args.data, "collections")
    if "collection_type" in raw.columns:  # drop Unsplash's editorial "topics"; keep user-made collections
        raw = raw[raw["collection_type"] == "collection"]
    raw = raw[["photo_id", "collection_id", "collection_title"]].dropna(subset=["photo_id", "collection_id"])
    titles = raw.drop_duplicates("collection_id").set_index("collection_id")["collection_title"]
    df = filter_pairs(raw.drop_duplicates(["photo_id", "collection_id"]),
                      args.min_photos_per_coll, args.min_colls_per_photo)
    photo_ids = np.sort(df["photo_id"].unique())
    coll_ids = np.sort(df["collection_id"].unique())
    A = build_matrix(df, photo_ids, coll_ids)
    print(f"raw pairs: {len(raw)},  after filtering: {A.nnz}")
    print(f"matrix: {A.shape[0]} photos x {A.shape[1]} collections, "
          f"{100 * A.nnz / (A.shape[0] * A.shape[1]):.3f}% nonzero")

    M = normalize(A)
    if args.center:  # PCA version. Dense, so only OK if the filtered matrix is small.
        Md = M.toarray()
        M = Md - Md.mean(axis=0, keepdims=True)
    k = min(args.k, min(M.shape) - 1)

    # ---- 2. SVD ----------------------------------------------------------------
    U, s, Vt = top_svd(M, k)
    total = (M.data ** 2).sum() if sp.issparse(M) else (M ** 2).sum()
    frac = s ** 2 / total
    print("share of matrix explained by top 10 patterns:", np.round(frac[:10], 4))

    plt.figure(figsize=(6, 3.5))
    plt.plot(np.arange(1, k + 1), frac, "o-", ms=3)
    plt.xlabel("pattern number"); plt.ylabel("share of ||M||_F^2  (sigma_i^2 / total)")
    plt.title("How much each SVD pattern explains"); plt.tight_layout()
    plt.savefig(os.path.join(out, "scree.png"), dpi=150)

    scores = U * s  # photo scores, scaled by importance
    np.save(os.path.join(out, "photo_scores.npy"), scores)
    np.savetxt(os.path.join(out, "photo_ids.txt"), photo_ids, fmt="%s")

    # ---- 3. describe the patterns ---------------------------------------------
    try:
        photos = read_tsv(args.data, "photos").set_index("photo_id")
        url = photos["photo_image_url"]
    except Exception:
        url = pd.Series(dtype=str)
    html = ["<html><body style='font-family:sans-serif'>"]
    for j in range(min(args.show, k)):
        html.append(f"<h2>Pattern {j + 1} &mdash; explains {100 * frac[j]:.2f}%</h2>")
        top_c = np.argsort(-Vt[j])[:10]
        bot_c = np.argsort(Vt[j])[:10]
        html.append("<p><b>High-score collections:</b> " +
                    "; ".join(str(titles.get(coll_ids[i], "?")) for i in top_c) + "</p>")
        html.append("<p><b>Low-score collections:</b> " +
                    "; ".join(str(titles.get(coll_ids[i], "?")) for i in bot_c) + "</p>")
        for label, idx in (("High", np.argsort(-U[:, j])[:12]), ("Low", np.argsort(U[:, j])[:12])):
            imgs = "".join(f"<img src='{url.get(photo_ids[i], '')}?w=160' height=110 style='margin:2px'>"
                           for i in idx)
            html.append(f"<p><b>{label}-score photos:</b><br>{imgs}</p>")
    html.append("</body></html>")
    with open(os.path.join(out, "patterns.html"), "w") as f:
        f.write("\n".join(html))

    # ---- 4. stability check (proposal step 5) ---------------------------------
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
