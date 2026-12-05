"""Stage 1, part 2: the photo-by-collection matrix, its graph, and data/processed/.

Pipeline role: scripts/clean.py uses it to build and save the matrix;
scripts/decompose.py and scripts/analyze.py use load_processed to read it
back. Imports column-name constants from src/data.py.

The matrix: A[i, j] = 1.0 if photo photo_ids[i] is in collection
collection_ids[j], else 0. A is a scipy.sparse CSR matrix; rows and columns
are in sorted ID order.

Building and trimming
  PhotoCollectionMatrix  A plus its row labels (photo_ids) and column labels
                         (collection_ids, collection_titles); shape, nnz,
                         density, row/column sums, and check() for matching sizes
  build_matrix           cleaned rows -> PhotoCollectionMatrix; every entry is
                         exactly 1, even for duplicate rows
  bipartite_components   connected components of the photo-collection graph
                         (photos and collections are nodes, each 1 is an edge),
                         using scipy.sparse.csgraph.connected_components
  largest_component      keep only the component with the most nodes
  subset                 restrict the matrix and its labels to chosen rows/columns

Files in data/processed/ (save function -> load function)
  A.npz, photo_ids.txt,     save_matrix -> load_matrix
  collections.csv             (load checks the labels match the matrix shape)
  photos.csv                save_photo_info -> load_photo_info
                              (load checks rows are in matrix row order)
  clean_config.json         written by scripts/clean.py (settings used)
  load_processed            loads all of the above into a Processed object
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from src.data import COLL, PHOTO, PHOTO_INFO_COLUMNS, TITLE

MATRIX_FILE = "A.npz"
PHOTO_FILE = "photo_ids.txt"
COLL_FILE = "collections.csv"
PHOTO_INFO_FILE = "photos.csv"
CLEAN_CONFIG_FILE = "clean_config.json"


@dataclass
class PhotoCollectionMatrix:
    """A 0/1 photo-by-collection matrix with its row and column labels.

    Attributes:
        A: CSR matrix of shape (n_photos, n_collections), entries 1.0.
        photo_ids: photo ID of each row.
        collection_ids: collection ID of each column.
        collection_titles: collection title of each column.
    """

    A: sp.csr_matrix
    photo_ids: np.ndarray
    collection_ids: np.ndarray
    collection_titles: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.A.shape

    @property
    def nnz(self) -> int:
        return self.A.nnz

    @property
    def density(self) -> float:
        """Fraction of entries that are nonzero (0.0 for an empty matrix)."""
        n, m = self.A.shape
        return self.A.nnz / (n * m) if n and m else 0.0

    def photos_per_collection(self) -> np.ndarray:
        """Number of photos in each collection (column sums)."""
        return np.asarray(self.A.sum(axis=0)).ravel().astype(int)

    def collections_per_photo(self) -> np.ndarray:
        """Number of collections each photo is in (row sums)."""
        return np.asarray(self.A.sum(axis=1)).ravel().astype(int)

    def check(self) -> None:
        """Raise ValueError if the labels do not match the matrix shape."""
        n, m = self.A.shape
        if len(self.photo_ids) != n:
            raise ValueError(f"{len(self.photo_ids)} photo IDs for {n} rows")
        if len(self.collection_ids) != m or len(self.collection_titles) != m:
            raise ValueError(
                f"{len(self.collection_ids)} collection IDs and "
                f"{len(self.collection_titles)} titles for {m} columns"
            )


def collection_titles(df: pd.DataFrame) -> pd.Series:
    """Return one title per collection_id (the first one seen)."""
    return df.groupby(COLL, sort=False)[TITLE].first()


def build_matrix(df: pd.DataFrame) -> PhotoCollectionMatrix:
    """Build the 0/1 photo-by-collection matrix from (photo_id, collection_id) rows.

    Rows and columns are in sorted ID order. Duplicate pairs give a single
    1, never a count above 1.
    """
    photo_ids, rows = np.unique(df[PHOTO].to_numpy(dtype=str), return_inverse=True)
    coll_ids, cols = np.unique(df[COLL].to_numpy(dtype=str), return_inverse=True)
    A = sp.csr_matrix(
        (np.ones(len(df)), (rows, cols)), shape=(len(photo_ids), len(coll_ids))
    )
    A.sum_duplicates()
    A.data[:] = 1.0  # duplicates were summed; reset every entry to exactly 1
    titles = collection_titles(df).reindex(coll_ids).to_numpy(dtype=object)
    return PhotoCollectionMatrix(A, photo_ids, coll_ids, titles)


def bipartite_components(A: sp.spmatrix) -> tuple[int, np.ndarray, np.ndarray]:
    """Find connected components of the bipartite photo-collection graph.

    Photos and collections are nodes, with an edge for each nonzero of A.

    Returns ``(n_components, photo_labels, collection_labels)``, where the
    labels give the component number of each row and each column.
    """
    n, m = A.shape
    r, c = A.nonzero()
    # Node i < n is photo i; node n + j is collection j. With directed=False,
    # each edge is followed both ways, so only the photo->collection half is needed.
    B = sp.csr_matrix((np.ones(len(r)), (r, n + c)), shape=(n + m, n + m))
    n_comp, labels = connected_components(B, directed=False)
    return n_comp, labels[:n], labels[n:]


def subset(
    M: PhotoCollectionMatrix, row_mask: np.ndarray, col_mask: np.ndarray
) -> PhotoCollectionMatrix:
    """Return the matrix restricted to the selected rows and columns."""
    A = M.A[row_mask][:, col_mask].tocsr()
    return PhotoCollectionMatrix(
        A,
        M.photo_ids[row_mask],
        M.collection_ids[col_mask],
        M.collection_titles[col_mask],
    )


def largest_component(
    M: PhotoCollectionMatrix,
) -> tuple[PhotoCollectionMatrix, dict[str, int]]:
    """Keep only the largest connected component (by number of nodes).

    Returns the trimmed matrix and a dict with ``n_components``,
    ``photos_dropped`` and ``collections_dropped``.
    """
    n_comp, photo_lab, coll_lab = bipartite_components(M.A)
    info = {"n_components": n_comp, "photos_dropped": 0, "collections_dropped": 0}
    if n_comp <= 1:
        return M, info
    sizes = np.bincount(np.concatenate([photo_lab, coll_lab]), minlength=n_comp)
    biggest = int(np.argmax(sizes))
    row_mask = photo_lab == biggest
    col_mask = coll_lab == biggest
    info["photos_dropped"] = int((~row_mask).sum())
    info["collections_dropped"] = int((~col_mask).sum())
    return subset(M, row_mask, col_mask), info


def save_matrix(M: PhotoCollectionMatrix, out_dir: str | Path) -> None:
    """Save the matrix, photo IDs, and collection table to ``out_dir``."""
    M.check()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / MATRIX_FILE, M.A.tocsr())
    (out / PHOTO_FILE).write_text(
        "".join(f"{pid}\n" for pid in M.photo_ids), encoding="utf-8"
    )
    pd.DataFrame(
        {
            COLL: M.collection_ids,
            TITLE: M.collection_titles,
            "n_photos": M.photos_per_collection(),
        }
    ).to_csv(out / COLL_FILE, index=False)


def load_matrix(out_dir: str | Path) -> PhotoCollectionMatrix:
    """Load files written by :func:`save_matrix` and check that the shapes match.

    Raises ValueError if the number of photo IDs or collections does not
    match the matrix shape.
    """
    out = Path(out_dir)
    A = sp.load_npz(out / MATRIX_FILE).tocsr()
    photo_ids = np.array(
        (out / PHOTO_FILE).read_text(encoding="utf-8").splitlines(), dtype=str
    )
    colls = pd.read_csv(
        out / COLL_FILE, dtype=str, keep_default_na=False, na_values=[]
    )
    M = PhotoCollectionMatrix(
        A,
        photo_ids,
        colls[COLL].to_numpy(dtype=str),
        colls[TITLE].to_numpy(dtype=object),
    )
    M.check()
    return M


def save_photo_info(info: pd.DataFrame, photo_ids, out_dir: str | Path) -> None:
    """Save photo information (one row per matrix row) to ``photos.csv``.

    Raises ValueError if ``info`` is not in the same order as ``photo_ids``.
    """
    if list(info[PHOTO]) != list(photo_ids):
        raise ValueError("photo info rows are not in the matrix row order")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info[PHOTO_INFO_COLUMNS].to_csv(out / PHOTO_INFO_FILE, index=False)


def load_photo_info(out_dir: str | Path, photo_ids=None) -> pd.DataFrame:
    """Load ``photos.csv``; empty fields are returned as empty strings.

    If ``photo_ids`` is given, raises ValueError unless the rows are in
    exactly that order.
    """
    info = pd.read_csv(
        Path(out_dir) / PHOTO_INFO_FILE, dtype=str, keep_default_na=False, na_values=[]
    )
    if photo_ids is not None and list(info[PHOTO]) != list(photo_ids):
        raise ValueError(f"{PHOTO_INFO_FILE} rows do not match {PHOTO_FILE}")
    return info


@dataclass
class Processed:
    """Everything stage 1 writes to the processed folder."""

    matrix: PhotoCollectionMatrix
    photos: pd.DataFrame
    clean_config: dict


def load_processed(out_dir: str | Path) -> Processed:
    """Load the matrix, photo information, and cleaning settings from ``out_dir``."""
    out = Path(out_dir)
    M = load_matrix(out)
    photos = load_photo_info(out, M.photo_ids)
    clean_config = json.loads((out / CLEAN_CONFIG_FILE).read_text(encoding="utf-8"))
    return Processed(M, photos, clean_config)
