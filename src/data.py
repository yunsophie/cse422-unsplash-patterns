"""Load, clean, and filter the Unsplash Lite collections data.

The raw data is one or more tab-separated files named ``collections.tsv*``.
Each row says that one photo was saved to one collection.

Typical use::

    df = read_collections(find_collection_files("data/unsplash-lite"))
    df, stats = clean_collections(df)  # drops topic rows by default
    df = filter_pairs(df, min_photo=5, min_coll=5)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PHOTO = "photo_id"
COLL = "collection_id"
TITLE = "collection_title"
COLLECTED_AT = "photo_collected_at"
TYPE = "collection_type"

#: Columns that must be present in every collections file.
REQUIRED_COLUMNS = [PHOTO, COLL, TITLE, COLLECTED_AT]

#: Value of ``collection_type`` for Unsplash's editorial topics
#: (as opposed to ``"collection"``, which users create).
TOPIC = "topic"


def find_collection_files(data_dir: str | Path) -> list[Path]:
    """Return the sorted list of ``collections.tsv*`` files in ``data_dir``.

    Raises FileNotFoundError if there are none.
    """
    files = sorted(Path(data_dir).glob("collections.tsv*"))
    if not files:
        raise FileNotFoundError(f"No collections.tsv* files found in {data_dir}")
    return files


def read_collections(paths: list[str | Path]) -> pd.DataFrame:
    """Read and concatenate collections TSV files.

    Every column is read as a string, so IDs such as ``"007"`` keep their
    leading zeros. Only empty fields become missing (NaN); text such as
    ``"NA"`` or ``"null"`` is kept as-is. Titles that contain tabs or line
    breaks are quoted in the raw files, so the default quote handling is used.

    Raises ValueError if a file is missing one of ``REQUIRED_COLUMNS``.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(
            path, sep="\t", dtype=str, keep_default_na=False, na_values=[""]
        )
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"{path} is missing columns {missing}; found {list(df.columns)}"
            )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def drop_missing_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose photo_id or collection_id is missing or blank."""
    ids = df[[PHOTO, COLL]]
    blank = ids.isna() | ids.apply(lambda s: s.str.strip().eq(""))
    return df[~blank.any(axis=1)].reset_index(drop=True)


def drop_duplicate_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the first row of each (photo_id, collection_id) pair."""
    return df.drop_duplicates(subset=[PHOTO, COLL], keep="first").reset_index(
        drop=True
    )


def drop_topics(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose collection_type is ``"topic"``.

    If the data has no ``collection_type`` column, it is returned unchanged.
    """
    if TYPE not in df.columns:
        return df
    return df[df[TYPE] != TOPIC].reset_index(drop=True)


def clean_collections(
    df: pd.DataFrame, keep_topics: bool = False
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop missing IDs, duplicate pairs, and (unless ``keep_topics``) topic rows.

    Topic rows (``collection_type == "topic"``) are Unsplash's editorial
    topics, not collections made by users, so they are dropped by default.

    Returns the cleaned data and a dict with the number of rows dropped at
    each stage: ``missing_ids``, ``duplicates``, ``topics``.
    """
    stats = {}
    n = len(df)
    df = drop_missing_ids(df)
    stats["missing_ids"] = n - len(df)

    n = len(df)
    df = drop_duplicate_pairs(df)
    stats["duplicates"] = n - len(df)

    n = len(df)
    if not keep_topics:
        df = drop_topics(df)
    stats["topics"] = n - len(df)
    return df, stats


def filter_pairs(
    df: pd.DataFrame, min_photo: int = 5, min_coll: int = 5
) -> pd.DataFrame:
    """Keep photos in >= ``min_photo`` collections and collections with >= ``min_coll`` photos.

    Removing a collection can push a photo below its threshold (and the
    other way round), so the filter repeats until a pass removes nothing.
    Each pass checks both thresholds against the current data. The result is
    the largest subset in which every photo and collection meets its
    threshold, and does not depend on the order in which rows are removed.

    Expects one row per (photo_id, collection_id) pair, so run
    ``drop_duplicate_pairs`` first.
    """
    while True:
        photo_deg = df[PHOTO].map(df[PHOTO].value_counts())
        coll_deg = df[COLL].map(df[COLL].value_counts())
        keep = (photo_deg >= min_photo) & (coll_deg >= min_coll)
        if keep.all():
            return df.reset_index(drop=True)
        df = df[keep]
