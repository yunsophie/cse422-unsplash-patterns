"""Stage 1, part 1: read the raw Unsplash TSV files and clean the rows.

Pipeline role: used by scripts/01_clean.py, and by the scripts and modules that
need other photo columns (read_photos); src/matrix.py imports its column-name
constants. Imports nothing from the project. Everything here works on pandas
DataFrames of rows; turning rows into a matrix happens in src/matrix.py.

Input files (in data/unsplash-lite/)
  collections.tsv*  one row per (photo, collection) save. Required columns:
                    photo_id, collection_id, collection_title,
                    photo_collected_at. Optional: collection_type
                    ("collection" for user-made, "topic" for Unsplash's own).
  photos.tsv*       one row per photo. photo_info keeps PHOTO_INFO_COLUMNS for
                    the gallery; read_photos keeps every column.

Reading
  find_files, find_collection_files, find_photo_files   locate the *.tsv* files
  read_tsv           read every column as a string, so IDs stay exact; only
                     empty fields become NaN; quoted tabs and line breaks in
                     titles are handled
  read_collections   read_tsv, checking the required collection columns
  read_photos        read_tsv, checking that photo_id is unique
  photo_info         the gallery columns for a list of photo IDs, in that order

Cleaning (each returns a new DataFrame)
  drop_missing_ids      drop rows with a missing or blank photo_id/collection_id
  drop_duplicate_pairs  drop repeated (photo_id, collection_id) pairs
  drop_topics           drop rows with collection_type == "topic"
  clean_collections     the three steps above in order (topics only unless
                        keep_topics=True); also returns how many rows each
                        step dropped
  filter_pairs          repeatedly drop photos in < min_photo collections and
                        collections with < min_coll photos until nothing changes

Typical use::

    df = read_collections(find_collection_files("data/unsplash-lite"))
    df, dropped = clean_collections(df)  # drops topic rows by default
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

#: Photo columns kept for the gallery (written to data/processed/photos.csv).
PHOTO_INFO_COLUMNS = [
    PHOTO, "photo_url", "photo_image_url", "photo_description", "ai_description",
]


def find_files(data_dir: str | Path, prefix: str) -> list[Path]:
    """Return the sorted list of ``<prefix>.tsv*`` files in ``data_dir``.

    Raises FileNotFoundError if there are none.
    """
    files = sorted(Path(data_dir).glob(f"{prefix}.tsv*"))
    if not files:
        raise FileNotFoundError(f"No {prefix}.tsv* files found in {data_dir}")
    return files


def find_collection_files(data_dir: str | Path) -> list[Path]:
    """Return the sorted list of ``collections.tsv*`` files in ``data_dir``."""
    return find_files(data_dir, "collections")


def find_photo_files(data_dir: str | Path) -> list[Path]:
    """Return the sorted list of ``photos.tsv*`` files in ``data_dir``."""
    return find_files(data_dir, "photos")


def read_tsv(paths: list[str | Path], required: list[str]) -> pd.DataFrame:
    """Read and concatenate Unsplash TSV files, with every column as a string.

    IDs such as ``"007"`` keep their leading zeros. Only empty fields become
    missing (NaN); text such as ``"NA"`` or ``"null"`` is kept as-is. Fields
    that contain tabs or line breaks are quoted in the raw files, so the
    default quote handling is used.

    Raises ValueError if a file is missing one of the ``required`` columns.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(
            path, sep="\t", dtype=str, keep_default_na=False, na_values=[""]
        )
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"{path} is missing columns {missing}; found {list(df.columns)}"
            )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def read_collections(paths: list[str | Path]) -> pd.DataFrame:
    """Read and concatenate collections TSV files (see :func:`read_tsv`).

    Raises ValueError if a file is missing one of ``REQUIRED_COLUMNS``.
    """
    return read_tsv(paths, REQUIRED_COLUMNS)


def read_photos(paths: list[str | Path]) -> pd.DataFrame:
    """Read and concatenate photos TSV files (see :func:`read_tsv`).

    Raises ValueError if a file has no ``photo_id`` or ``photo_image_url``
    column, or if a photo_id appears more than once.
    """
    df = read_tsv(paths, [PHOTO, "photo_image_url"])
    dup = df[PHOTO].duplicated()
    if dup.any():
        raise ValueError(f"{dup.sum()} duplicate photo_id values in photos files")
    return df


def photo_info(photos: pd.DataFrame, photo_ids) -> pd.DataFrame:
    """Return the gallery's photo columns for ``photo_ids``, in that order.

    Columns are ``PHOTO_INFO_COLUMNS``. Photos or columns not present in
    ``photos`` get empty strings, so the result always has one row per ID.
    """
    info = photos.set_index(PHOTO).reindex(pd.Index(photo_ids, name=PHOTO))
    out = pd.DataFrame({PHOTO: list(photo_ids)})
    for col in PHOTO_INFO_COLUMNS[1:]:
        values = info[col] if col in info.columns else pd.Series(index=info.index, dtype=str)
        out[col] = values.fillna("").to_numpy(dtype=object)
    return out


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


def read_keywords(paths: list[str | Path]) -> pd.DataFrame:
    """Read keywords.tsv* (one row per photo-keyword pair; see read_tsv).

    Returns columns photo_id and keyword, with keywords stripped and
    lowercased, and duplicate pairs and empty keywords removed. Every source
    is kept: keywords added by people and by Unsplash's AI tagging services.
    """
    df = read_tsv(paths, [PHOTO, "keyword"])[[PHOTO, "keyword"]].dropna()
    df["keyword"] = df["keyword"].str.strip().str.lower()
    df = df[df["keyword"] != ""]
    return df.drop_duplicates().reset_index(drop=True)


def keyword_sets(keywords: pd.DataFrame, photo_ids) -> list[frozenset]:
    """One frozenset of keywords per photo ID, in the order of ``photo_ids``.

    Photos with no keywords get an empty set.
    """
    grouped = keywords.groupby(PHOTO)["keyword"].agg(frozenset)
    return [grouped.get(pid, frozenset()) for pid in photo_ids]
