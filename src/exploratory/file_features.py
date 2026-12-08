"""File and camera details of each photo, for the upload-era test.

Pipeline role: exploratory follow-up, separate from clean -> decompose ->
analyze. Used by scripts/exploratory/era_features.py; can also be run on its own:

    conda run -n cse422 python -m src.exploratory.file_features

Reads the raw photos file (data/unsplash-lite/photos.tsv*) and
data/processed/photo_ids.txt. Writes data/embeddings/file_features.csv, one
row per photo in photo_ids.txt order, with a photo_id column and:

    width, height       original upload size in pixels (photo_width, photo_height)
    log_megapixels      log(width * height / 1e6)
    aspect_ratio        width / height
    portrait            1 if height > width (square photos are not portrait)
    featured            1 if photo_featured is "t"
    make_<name>         one-hot camera make (exif_camera_make, lowercased and
                        stripped): the TOP_MAKES most common makes among the
                        photos in photo_ids.txt (ties broken alphabetically),
                        then make_other and
                        make_missing (empty field). Exactly one is 1 per photo.

With ``merge_makes=True`` (``--merge-makes``), spellings of the same maker
are merged first (MAKE_ALIASES: nikon corporation -> nikon, the three Olympus
spellings -> olympus, fuji photo film co., ltd. -> fujifilm). Off by default,
so the original era-test results reproduce.

These are properties of the file, not of what the photo shows. No time column
is included on purpose: the era test compares these against upload date.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TOP_MAKES = 20
#: Spellings of the same camera maker (after lowercasing and stripping).
MAKE_ALIASES = {
    "nikon corporation": "nikon",
    "olympus corporation": "olympus",
    "olympus imaging corp.": "olympus",
    "fuji photo film co., ltd.": "fujifilm",
}
SOURCE_COLUMNS = ["photo_width", "photo_height", "photo_featured", "exif_camera_make"]


def clean_make(values: pd.Series, merge: bool = False) -> pd.Series:
    """Lowercase and strip camera makes; empty or missing -> NaN.

    With ``merge``, spellings in MAKE_ALIASES are replaced by one name.
    """
    s = values.astype("string").str.strip().str.lower()
    s = s.where(s.notna() & (s != ""), pd.NA)
    return s.replace(MAKE_ALIASES) if merge else s


def make_column_name(make: str) -> str:
    """Column name for a camera make: make_ + lowercase letters/digits joined by _."""
    return "make_" + re.sub(r"[^a-z0-9]+", "_", make).strip("_")


def file_features(photos: pd.DataFrame, photo_ids, top_makes: int = TOP_MAKES,
                  merge_makes: bool = False) -> pd.DataFrame:
    """File and camera features for ``photo_ids``, in that order (see the module docstring).

    ``photos`` is the raw photos table (src.data.read_photos). The top makes
    are counted among ``photo_ids`` only. Raises ValueError if a photo is
    missing from ``photos`` or two makes map to the same column name.
    """
    ids = pd.Index(list(photo_ids), name="photo_id")
    p = photos.set_index("photo_id")
    missing = ids.difference(p.index)
    if len(missing):
        raise ValueError(f"{len(missing)} photos missing from the photos table, "
                         f"e.g. {list(missing[:3])}")
    p = p.reindex(ids)
    width = pd.to_numeric(p["photo_width"], errors="coerce").to_numpy(float)
    height = pd.to_numeric(p["photo_height"], errors="coerce").to_numpy(float)
    ok = (width > 0) & (height > 0)
    out = pd.DataFrame({"photo_id": ids.to_numpy()})
    out["width"] = width
    out["height"] = height
    out["log_megapixels"] = np.where(ok, np.log(np.where(ok, width * height, 1.0) / 1e6), np.nan)
    out["aspect_ratio"] = np.where(ok, width / np.where(ok, height, 1.0), np.nan)
    out["portrait"] = np.where(ok, (height > width).astype(float), np.nan)
    featured = p["photo_featured"].astype("string").str.strip().str.lower()
    out["featured"] = np.where(featured.isna(), np.nan,
                               (featured == "t").astype(float)).astype(float)

    make = clean_make(p["exif_camera_make"], merge=merge_makes)
    counts = make.value_counts()
    ranked = sorted(counts.index, key=lambda m: (-counts[m], m))  # ties: alphabetical
    top = ranked[:top_makes]
    names = [make_column_name(m) for m in top]
    if len(set(names)) != len(names) or {"make_other", "make_missing"} & set(names):
        raise ValueError(f"camera makes collide after renaming: {names}")
    is_missing = make.isna().to_numpy()
    values = make.fillna("").to_numpy(object)  # "" never equals a real make
    for m, name in zip(top, names):
        out[name] = (values == m).astype(float)
    out["make_other"] = (~is_missing & ~np.isin(values, top)).astype(float)
    out["make_missing"] = is_missing.astype(float)
    return out


def make_columns(df: pd.DataFrame) -> list[str]:
    """The one-hot camera-make columns of a file_features table."""
    return [c for c in df.columns if c.startswith("make_")]


def main(argv=None) -> None:
    from src.data import find_photo_files, read_photos

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "unsplash-lite")
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--out", type=Path, default=None,
                   help="default data/embeddings/file_features.csv "
                        "(file_features_merged.csv with --merge-makes)")
    p.add_argument("--merge-makes", action="store_true",
                   help="merge spellings of the same camera maker (MAKE_ALIASES)")
    args = p.parse_args(argv)
    if args.out is None:
        name = "file_features_merged.csv" if args.merge_makes else "file_features.csv"
        args.out = ROOT / "data" / "embeddings" / name

    ids = (args.processed_dir / "photo_ids.txt").read_text(encoding="utf-8").splitlines()
    photos = read_photos(find_photo_files(args.raw_dir))
    df = file_features(photos, ids, merge_makes=args.merge_makes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    sums = df[make_columns(df)].sum(axis=1)
    print(f"wrote {args.out}: {len(df):,} photos, {df.shape[1] - 1} columns; "
          f"one-hot rows summing to 1: {(sums == 1).all()}")


if __name__ == "__main__":
    main()
