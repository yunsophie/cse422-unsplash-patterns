"""Stage 1: clean the raw Unsplash Lite files into the photo-by-collection matrix.

Run from the project root:

    conda run -n cse422 python scripts/01_clean.py --min-photo 5 --min-coll 5

Uses src/data.py (reading, cleaning, filtering), src/matrix.py (building the
matrix, largest component, saving) and src/config.py (settings). The next
stage is scripts/02_decompose.py.

Reads collections.tsv* and photos.tsv* from the raw folder (default
data/unsplash-lite/). Drops missing IDs and duplicate pairs, drops Unsplash
topic rows (unless --keep-topics), filters to photos in >= min_photo
collections and collections with >= min_coll photos, and keeps the largest
connected component. Prints summary statistics, including a table of other
thresholds.

Writes to the processed folder (default data/processed/):
    A.npz              the 0/1 photo-by-collection matrix (CSR)
    photo_ids.txt      one photo ID per line, in row order
    collections.csv    collection_id, collection_title, n_photos, in column order
    photos.csv         photo information for the gallery, in row order
    clean_config.json  the settings used and the resulting matrix size
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, add_config_args, config_from_args, write_json  # noqa: E402
from src.data import (  # noqa: E402
    COLL,
    PHOTO,
    TITLE,
    TYPE,
    clean_collections,
    filter_pairs,
    find_collection_files,
    find_photo_files,
    photo_info,
    read_collections,
    read_photos,
)
from src.matrix import (  # noqa: E402
    CLEAN_CONFIG_FILE,
    PhotoCollectionMatrix,
    build_matrix,
    largest_component,
    save_matrix,
    save_photo_info,
)

QUANTILES = [0.5, 0.9, 0.99, 1.0]
THRESHOLDS = [2, 3, 5, 10]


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


def run(cfg: Config) -> None:
    """Run stage 1 with the given settings."""
    print(f"Thresholds: min_photo={cfg.min_photo}, min_coll={cfg.min_coll}")
    print(f"Topic rows: {'kept' if cfg.keep_topics else 'dropped'}")

    # --- Raw data ---------------------------------------------------------
    files = find_collection_files(cfg.raw_dir)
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

    df, dropped = clean_collections(raw, keep_topics=cfg.keep_topics)
    print(f"Dropped for missing IDs:     {dropped['missing_ids']:,}")
    print(f"Dropped as duplicate pairs:  {dropped['duplicates']:,}")
    print(f"Dropped as topics:           {dropped['topics']:,}")
    print(f"Rows after cleaning:         {len(df):,}")
    n_titles = df.groupby(COLL)[TITLE].nunique()
    print(f"Collections with more than one title: {(n_titles > 1).sum():,}")

    # --- Filtering and connected components --------------------------------
    filtered = filter_pairs(df, min_photo=cfg.min_photo, min_coll=cfg.min_coll)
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

    # --- Photo information for the gallery ---------------------------------
    photo_files = find_photo_files(cfg.raw_dir)
    photos = read_photos(photo_files)
    info = photo_info(photos, M.photo_ids)
    n_missing = int((~pd.Index(M.photo_ids).isin(photos[PHOTO])).sum())
    header("Photo information")
    print("Files:", ", ".join(f.name for f in photo_files))
    print(f"Photos in photos files: {len(photos):,}")
    print(f"Matrix photos with no row in the photos files: {n_missing:,}")

    # --- Save ---------------------------------------------------------------
    out = Path(cfg.processed_dir)
    save_matrix(M, out)
    save_photo_info(info, M.photo_ids, out)
    write_json(out / CLEAN_CONFIG_FILE, {
        "settings": cfg.clean_settings(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collection_files": [f.name for f in files],
        "photo_files": [f.name for f in photo_files],
        "n_photos": M.shape[0],
        "n_collections": M.shape[1],
        "n_ones": M.nnz,
        "dropped_rows": dropped,
        "components_before_pruning": cc["n_components"],
    })
    header("Saved")
    print(f"{out}: A.npz {M.shape}, photo_ids.txt, collections.csv, photos.csv, "
          f"{CLEAN_CONFIG_FILE}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    run(config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
