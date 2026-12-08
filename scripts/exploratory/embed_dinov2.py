"""Compute DINOv2 ViT-S/14 image features from the cached photos.

Standalone script, separate from the clean -> decompose -> analyze pipeline,
like scripts/05_embed_clip.py (whose image cache and resume helpers it reuses). Runs
in the embedding environment:

    conda run -n cse422-embed python scripts/exploratory/embed_dinov2.py
    conda run -n cse422-embed python scripts/exploratory/embed_dinov2.py --limit 200 \
        --out-dir /some/scratch/dir          # smoke test

Why DINOv2: CLIP is trained to match images with captions, so it encodes what
a photo shows and may miss how it looks. DINOv2 is trained on images alone
(self-supervised) and keeps more of the visual style. Used by the upload-era
test (scripts/exploratory/era_features.py).

Reads:
    data/processed/photo_ids.txt      photo IDs in matrix row order
    data/embeddings/images/<id>.jpg   cached images from scripts/05_embed_clip.py
                                      (224 pixels wide). Nothing is downloaded:
                                      a photo without a cached image gets a NaN row.

Model: torch.hub.load("facebookresearch/dinov2", "dinov2_vits14") (the hub
code and weights are downloaded once into ~/.cache/torch/hub).

Preprocessing (see ``preprocess``): RGB; resize the shorter side to 224 with
bicubic resampling (as torchvision ``Resize(224, BICUBIC)`` does for PIL
images); center crop 224 x 224 (as ``CenterCrop(224)``); scale to [0, 1];
normalize with the ImageNet mean (0.485, 0.456, 0.406) and s.d. (0.229, 0.224,
0.225). Written in PIL and numpy so the tests can run without torch.

Features, from ``model.forward_features(x)``:
    cls        "x_norm_clstoken" (384), the same as model(x)
    patchmean  mean over the 256 patches of "x_norm_patchtokens" (384)
Neither is scaled to unit length.

Writes to --out-dir (default data/embeddings/):
    dinov2_vits14_cls.npy        float32 (n_photos, 384), photo_ids.txt order,
                                 NaN rows for photos with no usable image
    dinov2_vits14_patchmean.npy  float32 (n_photos, 384), same rows
    dinov2_vits14_ids.txt        photo IDs, same order as the rows
    dinov2_failed.txt            photo_id <TAB> reason, for each NaN row
    dinov2_meta.json             model, preprocessing, device, date, counts,
                                 run time, and the alignment check

Resuming: features are written batch by batch to dinov2_vits14.partial.npy
(see embed.PartialEmbeddings), so an interrupted run continues where it
stopped; the partial files are removed once the final files are written.

Alignment check (--verify, default 5): after the run, that many random photos
are recomputed one at a time and compared with their saved rows.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Reuse the image-cache layout and the resumable writer from scripts/05_embed_clip.py.
_spec = importlib.util.spec_from_file_location("embed", ROOT / "scripts" / "05_embed_clip.py")
embed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(embed)

HUB_REPO = "facebookresearch/dinov2"
MODEL_NAME = "dinov2_vits14"
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DIM = 384
PREPROCESSING = (f"RGB; resize shorter side to {SIZE} (PIL bicubic, as torchvision "
                 f"Resize); center crop {SIZE}x{SIZE} (as torchvision CenterCrop); "
                 "scale to [0,1]; normalize with ImageNet mean (0.485, 0.456, 0.406) "
                 "and s.d. (0.229, 0.224, 0.225)")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "embeddings")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "embeddings" / "images",
                   help="cached images written by scripts/05_embed_clip.py")
    p.add_argument("--limit", type=int, default=None, help="only the first N photos (for testing)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8, help="threads decoding images")
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--verify", type=int, default=5,
                   help="random photos to recompute one at a time as an alignment check")
    p.add_argument("--seed", type=int, default=0, help="seed for choosing --verify photos")
    return p.parse_args(argv)


# --- Preprocessing (no torch) ----------------------------------------------------


def resize_shorter(img, size: int = SIZE):
    """Resize so the shorter side is ``size``, keeping the aspect ratio.

    Matches torchvision ``Resize(size, interpolation=BICUBIC)`` on a PIL image:
    the longer side becomes int(size * long / short) (truncated).
    """
    from PIL import Image

    w, h = img.size
    if w <= h:
        new_w, new_h = size, int(size * h / w)
    else:
        new_w, new_h = int(size * w / h), size
    return img.resize((new_w, new_h), Image.BICUBIC)


def center_crop(img, size: int = SIZE):
    """Center ``size`` x ``size`` crop, rounded as torchvision ``CenterCrop``."""
    w, h = img.size
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))
    return img.crop((left, top, left + size, top + size))


def preprocess(img) -> np.ndarray:
    """PIL image -> normalized float32 array of shape (3, SIZE, SIZE)."""
    img = center_crop(resize_shorter(img.convert("RGB")))
    x = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, 3)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def load_image(path: Path) -> np.ndarray:
    """Open a cached image and preprocess it (raises on a missing or corrupt file)."""
    from PIL import Image

    with Image.open(path) as img:
        return preprocess(img)


def load_batch(ids: list[str], rows, cache_dir: Path, pool) -> tuple[list, list, dict]:
    """Preprocess the images for ``rows``: (arrays, positions in rows that worked, errors)."""
    def one(row):
        pid = ids[row]
        path = embed.cache_path(cache_dir, pid)
        if not path.exists():
            return pid, None, "no cached image"
        try:
            return pid, load_image(path), None
        except Exception as e:  # unreadable or corrupt image file
            return pid, None, f"could not read image: {type(e).__name__}: {e}"

    arrays, ok, errors = [], [], {}
    for pos, (pid, arr, err) in enumerate(pool.map(one, rows)):
        if err is None:
            arrays.append(arr)
            ok.append(pos)
        else:
            errors[pid] = err
    return arrays, ok, errors


# --- Model -----------------------------------------------------------------------------


def load_model(device):
    import torch

    model = torch.hub.load(HUB_REPO, MODEL_NAME)
    return model.eval().to(device)


def features(model, arrays: list[np.ndarray], device) -> np.ndarray:
    """(n, 768) float32: CLS token (first 384) then mean patch token (last 384)."""
    import torch

    x = torch.from_numpy(np.stack(arrays)).to(device)
    with torch.no_grad():
        out = model.forward_features(x)
        cls = out["x_norm_clstoken"]
        patch = out["x_norm_patchtokens"].mean(dim=1)
    return torch.cat([cls, patch], dim=1).float().cpu().numpy()


def embed_all(ids, cache_dir, args, model, device, out_dir):
    """Features for every photo (NaN rows for failures), resuming if possible."""
    from tqdm import tqdm

    n = len(ids)
    key = {"model": f"{HUB_REPO}:{MODEL_NAME}", "features": "cls+patchmean",
           "preprocessing": PREPROCESSING, "n": n, "dim": 2 * DIM,
           "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    partial = embed.PartialEmbeddings(out_dir, MODEL_NAME, key, n, 2 * DIM)
    todo = np.flatnonzero(~partial.done | np.isnan(partial.rows[:, 0]))
    if len(todo) < n:
        print(f"resuming: {n - len(todo):,} of {n:,} rows already done")

    errors = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in tqdm(range(0, len(todo), args.batch_size), desc="dinov2", unit="batch"):
            batch = todo[start:start + args.batch_size]
            values = np.full((len(batch), 2 * DIM), np.nan, dtype=np.float32)
            arrays, ok, errs = load_batch(ids, batch, cache_dir, pool)
            errors.update(errs)
            if arrays:
                values[ok] = features(model, arrays, device)
            partial.write(batch, values)

    out = np.array(partial.rows)
    partial.remove()
    return out, errors


def verify_rows(ids, saved: np.ndarray, cache_dir, model, device, n_check: int,
                seed: int) -> dict:
    """Recompute ``n_check`` random embedded photos one at a time; compare with ``saved``."""
    ok_rows = np.flatnonzero(~np.isnan(saved).any(axis=1))
    rows = np.random.default_rng(seed).choice(ok_rows, size=min(n_check, len(ok_rows)),
                                              replace=False)
    diffs, self_nearest = [], []
    valid = saved[ok_rows]
    for r in rows:
        fresh = features(model, [load_image(embed.cache_path(cache_dir, ids[r]))], device)[0]
        diffs.append(float(np.abs(fresh - saved[r]).max()))
        nearest = ok_rows[((valid - fresh) ** 2).sum(axis=1).argmin()]
        self_nearest.append(bool(nearest == r))
    # A batch of 1 and a batch of 64 can differ in the last float bits on a GPU,
    # so "identical" may be False while the rows are still correctly aligned.
    return {"photo_ids": [ids[r] for r in rows], "rows": [int(r) for r in rows],
            "max_abs_diff": diffs, "identical": bool(all(d == 0.0 for d in diffs)),
            "close_1e-4": bool(all(d < 1e-4 for d in diffs)),
            "nearest_saved_row_is_self": bool(all(self_nearest))}


def main(argv=None) -> None:
    args = parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    ids = (args.processed_dir / "photo_ids.txt").read_text(encoding="utf-8").splitlines()
    if args.limit is not None:
        ids = ids[:args.limit]
    print(f"{len(ids):,} photos (limit={args.limit}); image cache: {args.cache_dir}")

    import torch

    device = embed.pick_device(args.device)
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
    print(f"device: {device}" + (" (PYTORCH_ENABLE_MPS_FALLBACK=1)" if fallback else ""))
    t0 = time.perf_counter()
    model = load_model(device)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    feats, errors = embed_all(ids, args.cache_dir, args, model, device, out_dir)
    t_embed = time.perf_counter() - t0
    for row in np.flatnonzero(np.isnan(feats).any(axis=1)):  # NaN rows always count as failed
        errors.setdefault(ids[row], "no features produced")
    failed = np.array([pid in errors for pid in ids])
    feats[failed] = np.nan

    t0 = time.perf_counter()
    check = verify_rows(ids, feats, args.cache_dir, model, device, args.verify, args.seed)
    t_verify = time.perf_counter() - t0
    print(f"alignment check on {len(check['rows'])} photos: max abs diff "
          f"{max(check['max_abs_diff'], default=0):.2e}")

    np.save(out_dir / f"{MODEL_NAME}_cls.npy", feats[:, :DIM])
    np.save(out_dir / f"{MODEL_NAME}_patchmean.npy", feats[:, DIM:])
    (out_dir / f"{MODEL_NAME}_ids.txt").write_text("".join(f"{p}\n" for p in ids),
                                                   encoding="utf-8")
    (out_dir / "dinov2_failed.txt").write_text(
        "".join(f"{p}\t{errors[p]}\n" for p in ids if p in errors), encoding="utf-8")

    meta = {
        "model": f"torch.hub.load('{HUB_REPO}', '{MODEL_NAME}')",
        "features": {"cls": "forward_features(x)['x_norm_clstoken'] (384)",
                     "patchmean": "forward_features(x)['x_norm_patchtokens'].mean(patches) (384)",
                     "normalized": "no (raw features; L2-normalize before cosine similarity)"},
        "preprocessing": PREPROCESSING,
        "images": f"cached copies only ({args.cache_dir}); no downloads",
        "device": str(device),
        "mps_fallback": fallback,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_photos": len(ids),
        "n_embedded": int((~failed).sum()),
        "n_failed": int(failed.sum()),
        "row_order": "data/processed/photo_ids.txt" + (f" (first {args.limit})"
                                                        if args.limit else ""),
        "batch_size": args.batch_size,
        "alignment_check": check,
        "seconds": {"load_model": round(t_load, 1), "embed": round(t_embed, 1),
                    "verify": round(t_verify, 1),
                    "total": round(time.perf_counter() - t_start, 1)},
        "versions": {"torch": torch.__version__},
    }
    (out_dir / "dinov2_meta.json").write_text(json.dumps(meta, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"saved {MODEL_NAME}_cls.npy and _patchmean.npy {feats[:, :DIM].shape}: "
          f"{meta['n_embedded']:,} embedded, {meta['n_failed']:,} failed, "
          f"{meta['seconds']['total']:.1f}s total")


if __name__ == "__main__":
    main()
