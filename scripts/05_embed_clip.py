"""Compute CLIP image embeddings for every photo in the cleaned dataset.

Standalone script, separate from the clean -> decompose -> analyze pipeline.
It imports nothing from src/ and runs in its own conda environment:

    conda env create -f environment-embed.yml        # once
    conda run -n cse422-embed python scripts/05_embed_clip.py
    conda run -n cse422-embed python scripts/05_embed_clip.py --limit 200   # quick test

Reads (written by scripts/01_clean.py):
    data/processed/photo_ids.txt   photo IDs in matrix row order
    data/processed/photos.csv      photo_image_url for each photo

Steps:
  1. Download a small version of each photo (image URL + "?w=224&q=80"), with
     at most 8 parallel downloads, a 20-second timeout and 2 retries. Only
     https://images.unsplash.com URLs are downloaded, and redirects are not
     followed; any other URL is recorded as "skipped: unexpected host". Images
     are cached in data/embeddings/images/<photo_id>.jpg, so a rerun only
     downloads what is missing. Failures are not cached and are retried on
     the next run.
  2. Embed the images with open_clip (default ViT-B-32, laion2b_s34b_b79k) in
     batches on the best device (CUDA, then Apple MPS, then CPU), and scale
     each embedding to unit length.

Writes to data/embeddings/:
    clip_vitb32.npy       float32 (n_photos, dim), rows in photo_ids.txt order;
                          a photo that failed to download or decode is a row of NaN
    clip_vitb32_ids.txt   photo IDs, same order as the rows
    failed.txt            photo_id <TAB> error, for each failed photo
    meta.json             model, pretrained tag, device, date, counts, timings

Resuming: downloads are cached, and embeddings are written batch by batch to
clip_vitb32.partial.npy (with a record of finished rows), so an interrupted
run continues where it stopped. The partial files are removed once the final
files are written.

Unsplash's terms do not allow redistributing the images: data/ is in
.gitignore, so nothing written here is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL_SUFFIX = "w=224&q=80"
ALLOWED_HOST = "images.unsplash.com"
SKIPPED_HOST = "skipped: unexpected host"
PHOTO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # also keeps file names safe
RETRY_STATUS = {429, 500, 502, 503, 504}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "embeddings")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="downloaded images (default <out-dir>/images)")
    p.add_argument("--model", default="ViT-B-32")
    p.add_argument("--pretrained", default="laion2b_s34b_b79k")
    p.add_argument("--name", default="clip_vitb32", help="output file name prefix")
    p.add_argument("--limit", type=int, default=None, help="only the first N photos (for testing)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8, help="parallel downloads (max 8)")
    p.add_argument("--timeout", type=float, default=20.0, help="seconds per download")
    p.add_argument("--retries", type=int, default=2, help="retries after a failed download")
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = p.parse_args(argv)
    if not 1 <= args.workers <= 8:
        p.error("--workers must be between 1 and 8")
    return args


# --- Inputs -------------------------------------------------------------------


def load_photos(processed_dir: Path, limit: int | None) -> tuple[list[str], list[str]]:
    """Photo IDs in matrix row order, and the image URL for each.

    Raises ValueError if a photo in photo_ids.txt has no row in photos.csv.
    """
    ids = (processed_dir / "photo_ids.txt").read_text(encoding="utf-8").splitlines()
    if limit is not None:
        ids = ids[:limit]
    info = pd.read_csv(processed_dir / "photos.csv", dtype=str,
                       keep_default_na=False, na_values=[])
    url_by_id = dict(zip(info["photo_id"], info["photo_image_url"]))
    missing = [pid for pid in ids if pid not in url_by_id]
    if missing:
        raise ValueError(f"{len(missing)} photos have no row in photos.csv, e.g. {missing[:3]}")
    return ids, [url_by_id[pid] for pid in ids]


def is_allowed_url(image_url: str) -> bool:
    """True if the URL is https and its host is exactly images.unsplash.com.

    The whole network location must equal the host, so URLs with a port, a
    user name (``https://images.unsplash.com@other.site/``) or a look-alike
    host (``https://images.unsplash.company``) are rejected.
    """
    try:
        parts = urlsplit(image_url)
    except ValueError:
        return False
    return parts.scheme == "https" and parts.netloc == ALLOWED_HOST


def download_url(image_url: str) -> str:
    """Small-image URL: the image URL with ?w=224&q=80 added.

    Raises ValueError("skipped: unexpected host") for URLs that fail
    :func:`is_allowed_url`.
    """
    if not is_allowed_url(image_url):
        raise ValueError(SKIPPED_HOST)
    return f"{image_url}{'&' if '?' in image_url else '?'}{URL_SUFFIX}"


# --- Step 1: download -----------------------------------------------------------

_local = threading.local()


def _session() -> requests.Session:
    """One requests.Session per download thread."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = "cse422-course-project/1.0"
    return _local.session


def cache_path(cache_dir: Path, photo_id: str) -> Path:
    if not PHOTO_ID_RE.match(photo_id):
        raise ValueError(f"unexpected photo_id {photo_id!r}")
    return cache_dir / f"{photo_id}.jpg"


def download_one(photo_id: str, image_url: str, cache_dir: Path, timeout: float,
                 retries: int) -> str | None:
    """Download one photo into the cache unless it is already there.

    Returns None on success, or an error message. Retries connection errors,
    timeouts and 429/5xx responses, waiting 1 s, then 2 s, ... in between.
    The file is written to a temporary name and renamed when complete, so an
    interrupted download never leaves a broken cached file.
    """
    try:
        url = download_url(image_url)  # checked first: never use a disallowed URL
        path = cache_path(cache_dir, photo_id)
        if path.exists() and path.stat().st_size > 0:
            return None
    except ValueError as e:
        return str(e)
    error = "unknown error"
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(attempt)
        try:
            r = _session().get(url, timeout=timeout, allow_redirects=False)
            if r.status_code != 200:
                error = f"HTTP {r.status_code}"
                if r.status_code in RETRY_STATUS:
                    continue
                return error
            ctype = r.headers.get("Content-Type", "")
            if not ctype.startswith("image/"):
                return f"not an image (Content-Type {ctype!r})"
            if not r.content:
                return "empty response"
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return None
        except requests.RequestException as e:
            error = f"{type(e).__name__}: {e}"
    return f"{error} (after {retries + 1} attempts)"


def download_all(ids, urls, cache_dir: Path, workers: int, timeout: float,
                 retries: int) -> dict[str, str]:
    """Download every photo not yet cached. Returns {photo_id: error} for failures."""
    from tqdm import tqdm

    cache_dir.mkdir(parents=True, exist_ok=True)
    errors = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_one, pid, url, cache_dir, timeout, retries): pid
                   for pid, url in zip(ids, urls)}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="download",
                        unit="img"):
            err = fut.result()
            if err is not None:
                errors[futures[fut]] = err
    return errors


# --- Step 2: embed ---------------------------------------------------------------


def pick_device(requested: str):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PartialEmbeddings:
    """Embeddings written row by row to disk, so an interrupted run can resume.

    Files: <name>.partial.npy (float32 rows, memory-mapped), <name>.done.npy
    (which rows are finished), and <name>.partial.json (what the rows belong
    to). If the JSON does not match the current run (different photos or
    model), the partial files are discarded and the run starts over.
    """

    def __init__(self, out_dir: Path, name: str, key: dict, n: int, dim: int):
        self.paths = {s: out_dir / f"{name}.{s}" for s in ("partial.npy", "done.npy",
                                                            "partial.json")}
        old = None
        if all(p.exists() for p in self.paths.values()):
            old = json.loads(self.paths["partial.json"].read_text())
        if old == key:
            self.rows = np.load(self.paths["partial.npy"], mmap_mode="r+")
            self.done = np.load(self.paths["done.npy"])
        else:
            self.rows = np.lib.format.open_memmap(self.paths["partial.npy"], mode="w+",
                                                  dtype=np.float32, shape=(n, dim))
            self.rows[:] = np.nan
            self.done = np.zeros(n, dtype=bool)
            self.paths["partial.json"].write_text(json.dumps(key))
            self._save_done()

    def _save_done(self) -> None:
        tmp = self.paths["done.npy"].with_suffix(".tmp.npy")
        np.save(tmp, self.done)
        tmp.replace(self.paths["done.npy"])

    def write(self, rows: np.ndarray, values: np.ndarray) -> None:
        """Store finished rows (NaN rows for failures) and mark them done."""
        self.rows[rows] = values
        self.rows.flush()
        self.done[rows] = True
        self._save_done()

    def remove(self) -> None:
        del self.rows
        for p in self.paths.values():
            p.unlink(missing_ok=True)


def load_image(path: Path, preprocess):
    """Open a cached image and apply CLIP's preprocessing (raises on bad files)."""
    from PIL import Image

    with Image.open(path) as img:
        return preprocess(img.convert("RGB"))


def embed_all(ids, cache_dir, download_errors, args, device, out_dir):
    """Embed every downloaded photo. Returns (embeddings, {photo_id: error})."""
    import open_clip
    import torch
    from tqdm import tqdm

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device)
    model.eval()
    with torch.no_grad():
        dim = int(model.encode_image(torch.zeros(1, 3, 224, 224, device=device)).shape[1])

    n = len(ids)
    key = {"model": args.model, "pretrained": args.pretrained, "n": n, "dim": dim,
           "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    partial = PartialEmbeddings(out_dir, args.name, key, n, dim)
    # Rows not finished yet, plus earlier failures (NaN rows), which are retried
    # in case their image has downloaded since.
    todo = np.flatnonzero(~partial.done | np.isnan(partial.rows[:, 0]))
    if len(todo) < n:
        print(f"resuming: {n - len(todo):,} of {n:,} rows already embedded")

    errors = {}
    for start in tqdm(range(0, len(todo), args.batch_size), desc="embed", unit="batch"):
        batch = todo[start:start + args.batch_size]
        values = np.full((len(batch), dim), np.nan, dtype=np.float32)
        tensors, ok = [], []
        for pos, row in enumerate(batch):
            pid = ids[row]
            if pid in download_errors:
                continue
            try:
                tensors.append(load_image(cache_path(cache_dir, pid), preprocess))
                ok.append(pos)
            except Exception as e:  # unreadable or corrupt image file
                errors[pid] = f"could not read image: {type(e).__name__}: {e}"
        if tensors:
            with torch.no_grad():
                feats = model.encode_image(torch.stack(tensors).to(device)).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)
            values[ok] = feats.cpu().numpy()
        partial.write(batch, values)

    embeddings = np.array(partial.rows)
    partial.remove()
    return embeddings, errors, dim


def main(argv=None) -> None:
    args = parse_args(argv)
    out_dir = args.out_dir
    cache_dir = args.cache_dir or out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    ids, urls = load_photos(args.processed_dir, args.limit)
    print(f"{len(ids):,} photos (limit={args.limit}); image cache: {cache_dir}")

    t0 = time.perf_counter()
    download_errors = download_all(ids, urls, cache_dir, args.workers, args.timeout,
                                   args.retries)
    t_download = time.perf_counter() - t0
    print(f"download: {len(ids) - len(download_errors):,} ok, "
          f"{len(download_errors):,} failed, {t_download:.1f}s")

    device = pick_device(args.device)
    print(f"device: {device}")
    t0 = time.perf_counter()
    embeddings, read_errors, dim = embed_all(ids, cache_dir, download_errors, args,
                                             device, out_dir)
    t_embed = time.perf_counter() - t0

    errors = {**download_errors, **read_errors}
    nan_rows = np.isnan(embeddings).any(axis=1)
    for row in np.flatnonzero(nan_rows):  # safety net: NaN rows always count as failed
        errors.setdefault(ids[row], "no embedding produced")
    failed_rows = np.array([pid in errors for pid in ids])
    embeddings[failed_rows] = np.nan
    ok_norms = np.linalg.norm(embeddings[~failed_rows], axis=1)
    if len(ok_norms) and not np.allclose(ok_norms, 1.0, atol=1e-4):
        sys.exit("embeddings are not unit length; not saving")

    np.save(out_dir / f"{args.name}.npy", embeddings)
    (out_dir / f"{args.name}_ids.txt").write_text("".join(f"{p}\n" for p in ids),
                                                  encoding="utf-8")
    (out_dir / "failed.txt").write_text(
        "".join(f"{p}\t{errors[p]}\n" for p in ids if p in errors), encoding="utf-8")

    import open_clip
    import torch

    meta = {
        "model": args.model,
        "pretrained": args.pretrained,
        "device": str(device),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_photos": len(ids),
        "n_embedded": int((~failed_rows).sum()),
        "n_failed": int(failed_rows.sum()),
        "embedding_dim": dim,
        "normalized": "unit L2 norm",
        "row_order": "data/processed/photo_ids.txt" + (f" (first {args.limit})"
                                                        if args.limit else ""),
        "image_url_suffix": "?" + URL_SUFFIX,
        "seconds": {"download": round(t_download, 1), "embed": round(t_embed, 1),
                    "total": round(time.perf_counter() - t_start, 1)},
        "versions": {"torch": torch.__version__, "open_clip": open_clip.__version__},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out_dir / (args.name + '.npy')} {embeddings.shape}: "
          f"{meta['n_embedded']:,} embedded, {meta['n_failed']:,} failed, "
          f"{meta['seconds']['total']:.1f}s total")


if __name__ == "__main__":
    main()
