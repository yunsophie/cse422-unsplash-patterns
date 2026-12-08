"""Low-level image statistics for the upload-era test.

Pipeline role: exploratory follow-up, separate from clean -> decompose ->
analyze. Used by scripts/exploratory/era_features.py; can also be run on its own (main
environment):

    conda run -n cse422 python -m src.exploratory.image_stats

Reads the cached images written by scripts/05_embed_clip.py
(data/embeddings/images/<photo_id>.jpg, 224 pixels wide) and
data/processed/photo_ids.txt. Writes data/embeddings/image_stats.csv: a
photo_id column, then one column per statistic, one row per photo in
photo_ids.txt order. Photos without a cached image get NaN.

The question is whether photos from different years LOOK different (camera
quality, editing, color grading), so these describe how an image looks, not
what it shows. Each is computed on the whole cached image (no crop):

    brightness_mean, brightness_sd   mean and s.d. of V in HSV (0-1)
    saturation_mean                  mean S in HSV (0-1)
    hue_sin, hue_cos                 circular mean hue, as sin and cos of the
                                     mean angle. Each pixel is weighted by its
                                     saturation, because hue is undefined for
                                     gray pixels; an image with no saturated
                                     pixel gets (0, 0).
    contrast                         s.d. of grayscale (0-255)
    colorfulness                     Hasler and Suesstrunk (2003):
                                     sqrt(sd_rg^2 + sd_yb^2)
                                     + 0.3 sqrt(mean_rg^2 + mean_yb^2), with
                                     rg = R - G, yb = (R + G)/2 - B on 0-255
    sharpness                        variance of the 4-neighbor Laplacian of
                                     grayscale, over interior pixels only
    near_black, near_white           share of pixels with gray < 20 / > 235
    aspect_ratio                     cached image width / height

Grayscale is ITU-R 601 luma, 0.299 R + 0.587 G + 0.114 B, on 0-255 (what
PIL's "L" mode uses, without its rounding to integers).
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

COLUMNS = ["brightness_mean", "brightness_sd", "saturation_mean", "hue_sin", "hue_cos",
           "contrast", "colorfulness", "sharpness", "near_black", "near_white",
           "aspect_ratio"]
NEAR_BLACK, NEAR_WHITE = 20, 235


def grayscale(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) RGB on 0-255 -> (H, W) float luma on 0-255."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, W, 3) RGB on 0-255 -> hue, saturation, value, each (H, W) in [0, 1).

    Standard hexcone model (as colorsys.rgb_to_hsv); hue is 0 where the pixel is gray.
    """
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=-1)
    c = v - x.min(axis=-1)  # chroma
    s = np.divide(c, v, out=np.zeros_like(v), where=v > 0)
    safe = np.where(c > 0, c, 1.0)
    h = np.where(v == r, ((g - b) / safe) % 6.0,
                 np.where(v == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    h = np.where(c > 0, h / 6.0, 0.0)
    return h, s, v


def colorfulness(rgb: np.ndarray) -> float:
    """Hasler and Suesstrunk (2003) colorfulness of an RGB image on 0-255."""
    x = np.asarray(rgb, dtype=np.float64)
    rg = x[..., 0] - x[..., 1]
    yb = 0.5 * (x[..., 0] + x[..., 1]) - x[..., 2]
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                 + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbor Laplacian over interior pixels (0 if too small)."""
    g = np.asarray(gray, dtype=np.float64)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1])
    return float(lap.var())


def image_stats(rgb: np.ndarray) -> dict[str, float]:
    """All statistics in COLUMNS for one (H, W, 3) uint8 RGB image."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got shape {rgb.shape}")
    h, s, v = hsv(rgb)
    gray = grayscale(rgb)
    angle = 2.0 * np.pi * h
    ws, wc = float((s * np.sin(angle)).sum()), float((s * np.cos(angle)).sum())
    if np.hypot(ws, wc) > 1e-12:
        mean_angle = np.arctan2(ws, wc)
        hue_sin, hue_cos = float(np.sin(mean_angle)), float(np.cos(mean_angle))
    else:
        hue_sin = hue_cos = 0.0
    return {
        "brightness_mean": float(v.mean()),
        "brightness_sd": float(v.std()),
        "saturation_mean": float(s.mean()),
        "hue_sin": hue_sin,
        "hue_cos": hue_cos,
        "contrast": float(gray.std()),
        "colorfulness": colorfulness(rgb),
        "sharpness": laplacian_variance(gray),
        "near_black": float((gray < NEAR_BLACK).mean()),
        "near_white": float((gray > NEAR_WHITE).mean()),
        "aspect_ratio": rgb.shape[1] / rgb.shape[0],
    }


def stats_for_file(path: Path) -> dict[str, float] | None:
    """image_stats of an image file (converted to RGB); None if missing or unreadable."""
    from PIL import Image

    path = Path(path)
    if not path.exists():
        return None
    try:
        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"))
    except Exception:  # corrupt or unreadable file
        return None
    return image_stats(rgb)


def _progress(iterable, total: int, desc: str):
    """tqdm if it is installed (it is not in the main environment), else a line every 10%."""
    try:
        from tqdm import tqdm
    except ImportError:
        def plain():
            step = max(total // 10, 1)
            for i, item in enumerate(iterable, 1):
                if i % step == 0 or i == total:
                    print(f"{desc}: {i:,}/{total:,}", flush=True)
                yield item
        return plain()
    return tqdm(iterable, total=total, desc=desc)


def compute_all(photo_ids: list[str], cache_dir: Path, workers: int = 8) -> pd.DataFrame:
    """image_stats for every photo, in the order of photo_ids (NaN rows if no image)."""
    paths = [Path(cache_dir) / f"{pid}.jpg" for pid in photo_ids]
    if workers > 1:
        with Pool(workers) as pool:
            results = list(_progress(pool.imap(stats_for_file, paths, chunksize=64),
                                     len(paths), "image stats"))
    else:
        results = [stats_for_file(p) for p in _progress(paths, len(paths), "image stats")]
    nan_row = dict.fromkeys(COLUMNS, np.nan)
    df = pd.DataFrame([r if r is not None else nan_row for r in results], columns=COLUMNS)
    df.insert(0, "photo_id", list(photo_ids))
    return df


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "embeddings" / "images")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "embeddings" / "image_stats.csv")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N photos")
    args = p.parse_args(argv)

    ids = (args.processed_dir / "photo_ids.txt").read_text(encoding="utf-8").splitlines()
    ids = ids[:args.limit] if args.limit else ids
    df = compute_all(ids, args.cache_dir, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    n_missing = int(df[COLUMNS[0]].isna().sum())
    print(f"wrote {args.out}: {len(df):,} photos, {n_missing} without a cached image")


if __name__ == "__main__":
    main()
