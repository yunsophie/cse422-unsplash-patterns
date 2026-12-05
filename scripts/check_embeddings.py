"""Sanity check for the CLIP embeddings: are same-collection photos more similar?

Run from the project root after scripts/embed.py (needs scipy, so use the
main environment):

    conda run -n cse422 python scripts/check_embeddings.py

Standalone, like scripts/embed.py: imports nothing from src/.

Reads:
    data/processed/A.npz                    photo-by-collection matrix (rows in
                                            photo_ids.txt order)
    data/processed/photo_ids.txt
    data/embeddings/clip_vitb32.npy, clip_vitb32_ids.txt

Compares the mean cosine similarity of
  - same-collection pairs: pick a collection uniformly at random among those
    with at least 2 embedded photos, then two different photos from it;
  - random pairs: two different embedded photos chosen uniformly at random;
with 100,000 pairs of each and a fixed seed. Photos with NaN embeddings
(failed downloads) are skipped. Embeddings are unit length, so a dot product
is the cosine similarity.

Prints and writes results/embeddings_check.txt: both means, the difference
(with a z-score), and the fraction of same-collection pairs whose similarity
is above the median random pair.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--embeddings", type=Path,
                   default=ROOT / "data" / "embeddings" / "clip_vitb32.npy")
    p.add_argument("--pairs", type=int, default=100_000, help="pairs of each kind")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "embeddings_check.txt")
    return p.parse_args(argv)


def load_inputs(processed_dir: Path, emb_path: Path):
    """Embeddings and the matching rows of A, after checking the row order.

    The embeddings may cover only the first N photos (scripts/embed.py --limit).
    """
    E = np.load(emb_path)
    emb_ids = emb_path.with_name(emb_path.stem + "_ids.txt").read_text().splitlines()
    photo_ids = (processed_dir / "photo_ids.txt").read_text().splitlines()
    n = len(emb_ids)
    if emb_ids != photo_ids[:n] or E.shape[0] != n:
        raise ValueError("embedding rows are not in photo_ids.txt order")
    A = sp.load_npz(processed_dir / "A.npz").tocsc()[:n]
    return E, A


def same_collection_pairs(A_valid: sp.csc_matrix, E: np.ndarray, n_pairs: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Cosine similarity of random same-collection pairs, and the number of
    collections they were drawn from."""
    members = np.split(A_valid.indices, A_valid.indptr[1:-1])  # photo rows per collection
    eligible = [m for m in members if len(m) >= 2]
    picks = rng.integers(0, len(eligible), n_pairs)
    sims = np.empty(n_pairs)
    for t, c in enumerate(picks):
        i, j = rng.choice(eligible[c], size=2, replace=False)
        sims[t] = E[i] @ E[j]
    return sims, len(eligible)


def random_pairs(E: np.ndarray, n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    """Cosine similarity of random pairs of two different photos."""
    i = rng.integers(0, len(E), n_pairs)
    j = rng.integers(0, len(E) - 1, n_pairs)
    j[j >= i] += 1
    return np.einsum("ij,ij->i", E[i], E[j])


def main(argv=None) -> None:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    E, A = load_inputs(args.processed_dir, args.embeddings)
    valid = ~np.isnan(E).any(axis=1)
    Ev, Av = E[valid], A[valid]

    same, n_colls = same_collection_pairs(Av, Ev, args.pairs, rng)
    rand = random_pairs(Ev, args.pairs, rng)
    diff = same.mean() - rand.mean()
    z = diff / np.sqrt(same.var(ddof=1) / args.pairs + rand.var(ddof=1) / args.pairs)
    above = (same > np.median(rand)).mean()

    def se(x):
        return x.std(ddof=1) / np.sqrt(len(x))

    lines = [
        "CLIP embedding check: same-collection vs random cosine similarity",
        f"embeddings: {args.embeddings.name} {E.shape}; skipped {int((~valid).sum())} NaN rows",
        f"pairs of each kind: {args.pairs:,}; seed {args.seed}; "
        f"collections with >= 2 embedded photos: {n_colls:,}",
        "",
        f"same-collection mean cosine: {same.mean():.4f}  (s.e. {se(same):.4f})",
        f"random-pair mean cosine:     {rand.mean():.4f}  (s.e. {se(rand):.4f})",
        f"difference:                  {diff:+.4f}  (z = {z:.1f})",
        f"same-collection pairs above the median random pair: {above:.3f}",
        "",
        "PASS: same-collection photos are more similar" if diff > 0 and z > 3
        else "FAIL: same-collection photos are not clearly more similar",
    ]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
