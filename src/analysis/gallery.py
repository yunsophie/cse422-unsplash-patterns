"""Stage 3: patterns.html, a web page showing what each component looks like.

Pipeline role: used by scripts/03_analyze.py, which passes the collection titles
and the photo table from data/processed/photos.csv. Imports Decomposition
from src/decompose/base.py and share_of_total from spectrum.py.

  gallery_html   builds the page: for each of the first non-trivial
                 components, the highest- and lowest-scoring collection titles
                 (from Vt) and photos (from U, as thumbnails linking to
                 Unsplash)
  write_gallery  writes gallery_html to a file
  safe_url       keeps only http(s) URLs
  thumbnail_url  adds ?w=160 to an image URL for a small thumbnail

Moved from src/svd_patterns.py and src/pca.py. All text from the data
(collection titles, descriptions, URLs) is HTML-escaped, including inside
attributes, and only http(s) URLs are used for images and links.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.spectrum import share_of_total
from src.decompose.base import Decomposition


def safe_url(url) -> str:
    """Return ``url`` if it is an http(s) URL, else an empty string."""
    url = "" if url is None or (isinstance(url, float) and np.isnan(url)) else str(url)
    return url if url.startswith(("https://", "http://")) else ""


def thumbnail_url(url: str, width: int = 160) -> str:
    """Unsplash image URL resized to ``width`` pixels ('' if the URL is not http(s))."""
    url = safe_url(url)
    if not url:
        return ""
    return f"{url}{'&' if '?' in url else '?'}w={width}"


def _photo_html(row: pd.Series, score: float) -> str:
    photo_id = str(row["photo_id"])
    alt = row.get("ai_description") or row.get("photo_description") or photo_id
    src = thumbnail_url(row.get("photo_image_url"))
    tooltip = f"{photo_id}  score {score:+.4f}"
    img = (f"<img src=\"{escape(src, quote=True)}\" "
           f"alt=\"{escape(str(alt), quote=True)}\" "
           f"title=\"{escape(tooltip, quote=True)}\" "
           "height=\"110\" loading=\"lazy\">")
    link = safe_url(row.get("photo_url"))
    if link:
        return f"<a href=\"{escape(link, quote=True)}\">{img}</a>"
    return img


def _titles_html(titles: np.ndarray, idx: np.ndarray) -> str:
    return "; ".join(escape(str(titles[i])) for i in idx)


def gallery_html(
    decomp: Decomposition,
    collection_titles: np.ndarray,
    photos: pd.DataFrame,
    n_components: int = 20,
    n_photos: int = 12,
    n_collections: int = 10,
    heading: str = "",
) -> str:
    """Build the HTML page for the first ``n_components`` non-trivial components.

    ``photos`` must have one row per matrix row (same order as ``decomp.U``)
    with the columns of data/processed/photos.csv.
    """
    if len(photos) != decomp.n_photos or len(collection_titles) != decomp.n_collections:
        raise ValueError("photos / collection titles do not match the decomposition")
    share, label = share_of_total(decomp)
    parts = [
        "<!DOCTYPE html>",
        "<html><head><meta charset=\"utf-8\">",
        f"<title>{escape(decomp.method)} patterns</title>",
        "<style>body{font-family:sans-serif;margin:24px;max-width:1400px}"
        "img{margin:2px;border-radius:3px}h2{margin-top:36px}</style>",
        "</head><body>",
        f"<h1>{escape(decomp.method)}: top patterns</h1>",
    ]
    if heading:
        parts.append(f"<p>{escape(heading)}</p>")
    if decomp.n_trivial:
        parts.append(f"<p>Skipping the first {decomp.n_trivial} component(s), which are "
                     "not themes.</p>")
    for j in decomp.nontrivial(n_components):
        u, v = decomp.U[:, j], decomp.Vt[j]
        title = f"Component {j + 1} &mdash; singular value {decomp.s[j]:.4f}"
        if share is not None:
            title += f", {escape(label)} {100 * share[j]:.2f}%"
        parts.append(f"<h2>{title}</h2>")
        parts.append("<p><b>High-score collections:</b> "
                     + _titles_html(collection_titles, np.argsort(-v)[:n_collections]) + "</p>")
        parts.append("<p><b>Low-score collections:</b> "
                     + _titles_html(collection_titles, np.argsort(v)[:n_collections]) + "</p>")
        for side, idx in (("High", np.argsort(-u)[:n_photos]), ("Low", np.argsort(u)[:n_photos])):
            imgs = "".join(_photo_html(photos.iloc[i], u[i]) for i in idx)
            parts.append(f"<p><b>{side}-score photos:</b><br>{imgs}</p>")
    parts.append("</body></html>")
    return "\n".join(parts)


def write_gallery(decomp: Decomposition, collection_titles, photos, path, **kwargs) -> None:
    """Write :func:`gallery_html` to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gallery_html(decomp, collection_titles, photos, **kwargs), encoding="utf-8")
