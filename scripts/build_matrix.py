"""Clean the Unsplash Lite collections data and build the photo-by-collection matrix.

Run from the project root:

    conda run -n cse422 python scripts/build_matrix.py --min-photo 5 --min-coll 5

Steps: read every collections.tsv* file, drop missing IDs and duplicate pairs,
drop Unsplash topic rows (unless --keep-topics), filter to photos in >= min_photo
collections and collections with >= min_coll photos, keep the largest
connected component, and save the result to data/processed/. Prints summary
statistics along the way, including a table of other thresholds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    COLL,
    PHOTO,
    TITLE,
    TYPE,
    clean_collections,
    filter_pairs,
    find_collection_files,
    read_collections,
)
from src.matrix import (  # noqa: E402
    PhotoCollectionMatrix,
    build_matrix,
    largest_component,
    save_matrix,
)

QUANTILES = [0.5, 0.9, 0.99, 1.0]
THRESHOLDS = [2, 3, 5, 10]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min-photo", type=int, default=5,
                   help="keep photos in at least this many collections (default 5)")
    p.add_argument("--min-coll", type=int, default=5,
                   help="keep collections with at least this many photos (default 5)")
    p.add_argument("--keep-topics", action="store_true",
                   help="keep rows with collection_type == 'topic' (default: drop them)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "unsplash-lite")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    return p.parse_args(argv)


def header(text: str) -> None:
    print(f"\n=== {text} ===")


def size_stats(df: pd.DataFrame) -> dict[str, float]:
    """Photos, collections, 1s, and density of the (deduplicated) pair list."""
    n_p, n_c, n = df[PHOTO].nunique(), df[COLL].nunique(), len(df)
    return {"photos": n_p, "collections": n_c, "ones": n,
            "density": n / (n_p * n_c) if n_p and n_c else 0.0}


def matrix_stats(M: PhotoCollectionMatrix) -> dict[str, float]:
    n_p, n_c = M.shape
    return {"photos": n_p, "collections": n_c, "ones": M.nnz, "density": M.density}


def degree_quantiles(df: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of collections per photo and photos per collection."""
    per_photo = df[PHOTO].value_counts()
    per_coll = df[COLL].value_counts()
    rows = {
        "collections per photo": per_photo.quantile(QUANTILES).to_numpy(),
        "photos per collection": per_coll.quantile(QUANTILES).to_numpy(),
    }
    return pd.DataFrame(rows, index=["50%", "90%", "99%", "max"]).T


def print_stats_table(stages: dict[str, dict[str, float]]) -> None:
    table = pd.DataFrame(stages).T
    for col in ["photos", "collections", "ones"]:
        table[col] = table[col].astype(int).map("{:,}".format)
    table["density"] = table["density"].map("{:.3e}".format)
    print(table.to_string())


def threshold_table(df: pd.DataFrame, thresholds: list[int]) -> pd.DataFrame:
    """Size after filter_pairs + largest component, for min_photo = min_coll = t."""
    rows = []
    for t in thresholds:
        filtered = filter_pairs(df, min_photo=t, min_coll=t)
        if len(filtered) == 0:
            rows.append({"threshold": t, "photos": 0, "collections": 0, "ones": 0,
                         "components": 0, "density": 0.0})
            continue
        M, info = largest_component(build_matrix(filtered))
        rows.append({"threshold": t, "photos": M.shape[0], "collections": M.shape[1],
                     "ones": M.nnz, "components": info["n_components"],
                     "density": M.density})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    args = parse_args(argv)
    print(f"Thresholds: min_photo={args.min_photo}, min_coll={args.min_coll}")
    print(f"Topic rows: {'kept' if args.keep_topics else 'dropped'}")

    # --- Raw data ---------------------------------------------------------
    files = find_collection_files(args.data_dir)
    raw = read_collections(files)
    header("Raw data")
    print("Files:", ", ".join(f.name for f in files))
    print("Columns:", ", ".join(raw.columns))
    print(f"Rows:               {len(raw):,}")
    print(f"Unique photos:      {raw[PHOTO].nunique():,}")
    print(f"Unique collections: {raw[COLL].nunique():,}")
    if TYPE in raw.columns:
        counts = raw[TYPE].value_counts(dropna=False)
        print("Rows by collection_type:",
              ", ".join(f"{k}={v:,}" for k, v in counts.items()))

    df, dropped = clean_collections(raw, keep_topics=args.keep_topics)
    print(f"Dropped for missing IDs:     {dropped['missing_ids']:,}")
    print(f"Dropped as duplicate pairs:  {dropped['duplicates']:,}")
    print(f"Dropped as topics:           {dropped['topics']:,}")
    print(f"Rows after cleaning:         {len(df):,}")
    n_titles = df.groupby(COLL)[TITLE].nunique()
    print(f"Collections with more than one title: {(n_titles > 1).sum():,}")

    # --- Filtering and connected components --------------------------------
    filtered = filter_pairs(df, min_photo=args.min_photo, min_coll=args.min_coll)
    if len(filtered) == 0:
        header("Filtering removed everything")
        print(threshold_table(df, THRESHOLDS).to_string(index=False))
        sys.exit("Nothing survived filtering; no files were saved.")
    M_filtered = build_matrix(filtered)
    M, cc = largest_component(M_filtered)

    header("Before and after filtering")
    print_stats_table({
        "before filtering": size_stats(df),
        "after filter_pairs": matrix_stats(M_filtered),
        "after largest component": matrix_stats(M),
    })

    header("Degree quantiles before filtering")
    print(degree_quantiles(df).to_string(float_format="{:,.0f}".format))
    header("Degree quantiles after filtering (final matrix)")
    final_pairs = pd.DataFrame({
        PHOTO: np.repeat(M.photo_ids, np.diff(M.A.indptr)),
        COLL: M.collection_ids[M.A.indices],
    })
    print(degree_quantiles(final_pairs).to_string(float_format="{:,.0f}".format))

    header("Connected components (after filtering)")
    print(f"Components:            {cc['n_components']:,}")
    print(f"Photos dropped:        {cc['photos_dropped']:,}")
    print(f"Collections dropped:   {cc['collections_dropped']:,}")

    header("Threshold table (min_photo = min_coll = t; after filtering + largest component)")
    table = threshold_table(df, THRESHOLDS)
    print(table.to_string(index=False, formatters={
        "photos": "{:,}".format, "collections": "{:,}".format,
        "ones": "{:,}".format, "components": "{:,}".format,
        "density": "{:.3e}".format}))

    header("20 most common collection titles (final matrix; number of collections)")
    titles = pd.Series(M.collection_titles).value_counts().head(20)
    print(titles.to_string())

    # --- Save ---------------------------------------------------------------
    save_matrix(M, args.out_dir)
    header("Saved")
    print(f"{args.out_dir}: A.npz {M.shape}, photo_ids.txt, collections.csv")


if __name__ == "__main__":
    main()
