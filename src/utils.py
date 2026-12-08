"""Small helpers shared by several scripts and modules.

  load_embeddings  embeddings aligned to photo_ids.txt, with a mask of the
                   rows that have one (used by scripts/07_visual_test.py)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_embeddings(emb_path: Path, photo_ids) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings in the order of ``photo_ids``, and a mask of rows without NaN.

    Raises ValueError if the embedding file's IDs are not exactly photo_ids.
    """
    emb_path = Path(emb_path)
    E = np.load(emb_path)
    ids = emb_path.with_name(emb_path.stem + "_ids.txt").read_text(encoding="utf-8").splitlines()
    if ids != list(photo_ids) or len(E) != len(ids):
        raise ValueError(f"{emb_path} rows do not match photo_ids.txt")
    return E, ~np.isnan(E).any(axis=1)

