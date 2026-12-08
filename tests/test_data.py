"""Tests for stage 1: src/data.py and src/matrix.py.

Covers reading (IDs kept as strings, quoted line breaks, missing columns),
dropping missing IDs, duplicates and topics, filter_pairs (including a case
that needs a second pass), building the matrix (every entry 1, row/column
order), the largest connected component, and save/load.

Run from the project root with:  conda run -n cse422 pytest
"""

import numpy as np
import pandas as pd
import pytest

from src.data import (
    clean_collections,
    drop_duplicate_pairs,
    drop_missing_ids,
    drop_topics,
    filter_pairs,
    read_collections,
)
from src.matrix import build_matrix, largest_component, load_matrix, save_matrix


def pairs(rows, titles=None):
    """Make a collections DataFrame from (photo_id, collection_id) tuples."""
    df = pd.DataFrame(rows, columns=["photo_id", "collection_id"])
    titles = titles or {}
    df["collection_title"] = [titles.get(c, f"title {c}") for c in df["collection_id"]]
    return df


def pair_set(df):
    return set(zip(df["photo_id"], df["collection_id"]))


# --- Loading and cleaning ---------------------------------------------------


def test_read_collections_keeps_ids_as_strings(tmp_path):
    f = tmp_path / "collections.tsv000"
    f.write_text(
        "photo_id\tcollection_id\tcollection_title\tphoto_collected_at\n"
        "007\t0042\tNA\t2020-01-01 00:00:00\n"
        '\t17\t"two\nlines"\t2020-01-01 00:00:00\n',
        encoding="utf-8",
    )
    df = read_collections([f])
    assert df.loc[0, "photo_id"] == "007"
    assert df.loc[0, "collection_id"] == "0042"
    assert df.loc[0, "collection_title"] == "NA"  # not turned into a missing value
    assert pd.isna(df.loc[1, "photo_id"])  # empty field is missing
    assert df.loc[1, "collection_title"] == "two\nlines"  # quoted line break


def test_read_collections_rejects_missing_columns(tmp_path):
    f = tmp_path / "collections.tsv000"
    f.write_text("photo_id\tcollection_title\nabc\tx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="collection_id"):
        read_collections([f])


def test_missing_ids_are_removed():
    df = pd.DataFrame(
        {
            "photo_id": ["p1", None, "p3", "  ", "p5"],
            "collection_id": ["c1", "c2", None, "c4", "c5"],
            "collection_title": ["a", "b", "c", "d", "e"],
        }
    )
    out = drop_missing_ids(df)
    assert pair_set(out) == {("p1", "c1"), ("p5", "c5")}


def test_duplicate_pairs_are_removed():
    df = pairs([("p1", "c1"), ("p1", "c1"), ("p1", "c2"), ("p2", "c1"), ("p1", "c1")])
    out = drop_duplicate_pairs(df)
    assert len(out) == 3
    assert pair_set(out) == {("p1", "c1"), ("p1", "c2"), ("p2", "c1")}


def test_clean_collections_counts_and_topics():
    df = pairs([("p1", "c1"), ("p1", "c1"), (None, "c2"), ("p2", "t1")])
    df["collection_type"] = ["collection", "collection", "collection", "topic"]

    kept, stats = clean_collections(df, keep_topics=True)
    assert stats == {"missing_ids": 1, "duplicates": 1, "topics": 0}
    assert pair_set(kept) == {("p1", "c1"), ("p2", "t1")}

    dropped, stats = clean_collections(df, keep_topics=False)
    assert stats == {"missing_ids": 1, "duplicates": 1, "topics": 1}
    assert pair_set(dropped) == {("p1", "c1")}
    no_topics = drop_topics(df)
    assert len(no_topics) == 3
    assert (no_topics["collection_type"] == "collection").all()


def test_topics_dropped_by_default():
    df = pairs([("p1", "c1"), ("p2", "c1"), ("p1", "t1"), ("p3", "t1")])
    df["collection_type"] = ["collection", "collection", "topic", "topic"]
    out, stats = clean_collections(df)
    assert stats["topics"] == 2
    assert pair_set(out) == {("p1", "c1"), ("p2", "c1")}
    assert "topic" not in set(out["collection_type"])


# --- filter_pairs -----------------------------------------------------------


def test_filter_pairs_needs_a_second_pass():
    # min_photo = min_coll = 2.
    #   c1: p1, p2        c2: p1, p2, p3        c3: p3
    # Pass 1: every photo is in 2 collections, but c3 has only 1 photo -> drop c3.
    # Pass 2: p3 is now in only 1 collection (c2) -> drop p3.
    df = pairs(
        [("p1", "c1"), ("p2", "c1"), ("p1", "c2"), ("p2", "c2"), ("p3", "c2"), ("p3", "c3")]
    )

    # A single pass would remove c3 but keep p3.
    deg_p = df["photo_id"].map(df["photo_id"].value_counts())
    deg_c = df["collection_id"].map(df["collection_id"].value_counts())
    one_pass = df[(deg_p >= 2) & (deg_c >= 2)]
    assert "p3" in set(one_pass["photo_id"])

    out = filter_pairs(df, min_photo=2, min_coll=2)
    assert pair_set(out) == {("p1", "c1"), ("p2", "c1"), ("p1", "c2"), ("p2", "c2")}
    assert (out["photo_id"].value_counts() >= 2).all()
    assert (out["collection_id"].value_counts() >= 2).all()


def test_filter_pairs_can_remove_everything():
    df = pairs([("p1", "c1"), ("p2", "c2")])
    assert len(filter_pairs(df, min_photo=2, min_coll=2)) == 0


# --- Building the matrix ----------------------------------------------------


def test_build_matrix_entries_and_order():
    df = pairs([("pB", "c2"), ("pA", "c1"), ("pB", "c1"), ("pB", "c2"), ("pC", "c3")])
    M = build_matrix(df)

    assert M.shape == (3, 3)
    assert np.all(M.A.data == 1.0)  # the duplicate (pB, c2) is 1, not 2
    assert M.A.max() == 1.0
    assert M.nnz == 4

    row = {p: i for i, p in enumerate(M.photo_ids)}
    col = {c: j for j, c in enumerate(M.collection_ids)}
    for p, c in pair_set(df):
        assert M.A[row[p], col[c]] == 1.0
    for j, c in enumerate(M.collection_ids):
        assert M.collection_titles[j] == f"title {c}"


def test_saved_ids_match_matrix_order(tmp_path):
    df = pairs([("pB", "c2"), ("pA", "c1"), ("pB", "c1"), ("pC", "c3")])
    M = build_matrix(df)
    save_matrix(M, tmp_path)

    saved_photos = (tmp_path / "photo_ids.txt").read_text().splitlines()
    saved_colls = pd.read_csv(tmp_path / "collections.csv", dtype=str)
    assert saved_photos == list(M.photo_ids)
    assert list(saved_colls["collection_id"]) == list(M.collection_ids)
    assert list(saved_colls["n_photos"].astype(int)) == list(M.photos_per_collection())
    for i, p in enumerate(saved_photos):
        for j, c in enumerate(saved_colls["collection_id"]):
            assert M.A[i, j] == (1.0 if (p, c) in pair_set(df) else 0.0)


# --- Connected components ---------------------------------------------------


def test_largest_component_keeps_bigger_block():
    # Block 1: p1, p2, p3 x c1, c2 (5 nodes). Block 2: p4 x c3 (2 nodes).
    df = pairs(
        [("p1", "c1"), ("p2", "c1"), ("p2", "c2"), ("p3", "c2"), ("p4", "c3")]
    )
    M, info = largest_component(build_matrix(df))
    assert info == {"n_components": 2, "photos_dropped": 1, "collections_dropped": 1}
    assert list(M.photo_ids) == ["p1", "p2", "p3"]
    assert list(M.collection_ids) == ["c1", "c2"]
    assert M.nnz == 4
    assert list(M.collection_titles) == ["title c1", "title c2"]


def test_largest_component_single_block_unchanged():
    M0 = build_matrix(pairs([("p1", "c1"), ("p2", "c1")]))
    M, info = largest_component(M0)
    assert info["n_components"] == 1
    assert M is M0


# --- Saving and loading -----------------------------------------------------


def test_save_load_roundtrip(tmp_path):
    titles = {"c1": 'has, comma "and quotes"', "c2": "NA", "c3": "two\nlines", "c4": ""}
    df = pairs(
        [("-abc", "c1"), ("p_2", "c1"), ("p_2", "c2"), ("null", "c3"), ("-abc", "c4")],
        titles=titles,
    )
    M = build_matrix(df)
    save_matrix(M, tmp_path)
    L = load_matrix(tmp_path)

    assert (L.A != M.A).nnz == 0
    assert L.shape == M.shape
    assert list(L.photo_ids) == list(M.photo_ids)
    assert list(L.collection_ids) == list(M.collection_ids)
    assert list(L.collection_titles) == list(M.collection_titles)


def test_load_rejects_mismatched_files(tmp_path):
    M = build_matrix(pairs([("p1", "c1"), ("p2", "c1")]))
    save_matrix(M, tmp_path)
    (tmp_path / "photo_ids.txt").write_text("p1\n")  # one ID for two rows
    with pytest.raises(ValueError, match="photo IDs"):
        load_matrix(tmp_path)
