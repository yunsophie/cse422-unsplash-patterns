"""EXPLORATORY: correlate component scores with photo metadata the decomposition never saw.

Run from the project root (reads existing results only; reruns nothing):

    conda run -n cse422 python scripts/exploratory/explore_metadata.py

This is the open-ended scan that turned up the upload-date and download
patterns followed up in scripts/exploratory/era_analysis.py. It was not planned in
advance: about 600 correlations were examined (3 methods x 10 non-trivial
components x 21 metadata features = 630 Spearman correlations, each also
computed with collection count partialled out). With ~22,000 photos almost
every correlation is "significant"; only effect sizes are reported, and
anything near the 0.2 reporting cutoff could be chance among 630 tries.

Reads data/processed/, results/decomposition/{svd-reg,svd,pca}.npz and the raw
photos, colors and collections files. Writes to results/era/:

    metadata_correlations.csv  all 630 correlations: Spearman rho and partial
                               rho controlling for collection count
    explore_metadata.txt       the report printed below: correlations with
                               |partial rho| >= 0.2, checks of the upload-date
                               components (prolific photographers, within one
                               photographer, upload year vs. orientation), and
                               downloads of flower photos at equal collection
                               count

Scores: degree-adjusted for svd and svd-reg, U * s for pca; first 10
non-trivial components, numbered from 1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exploratory.era import N_COMPONENTS, decimal_year, photo_metadata  # noqa: E402
from src.analysis.scores import degree_adjusted  # noqa: E402
from src.config import add_config_args, config_from_args  # noqa: E402
from src.data import find_files, find_photo_files, read_photos  # noqa: E402
from src.decompose import load  # noqa: E402
from src.matrix import load_matrix  # noqa: E402

METHODS = ["svd-reg", "svd", "pca"]
REPORT_CUTOFF = 0.2  # |partial rho| listed in the report
PROLIFIC = 30  # photographers with this many photos or more are dropped in a check
EXTREME_N = 300  # photos per end of a component in the drill-down
FLOWER_COMPONENT = 2  # svd-reg non-trivial component whose positive end is flowers
FLOWER_N = 500


def partial_spearman(x: np.ndarray, y: np.ndarray, *controls: np.ndarray) -> tuple[float, float, int]:
    """Spearman rho, partial rho controlling for ``controls`` (ranks regressed out), and n."""
    m = ~(np.isnan(x) | np.isnan(y))
    for z in controls:
        m &= ~np.isnan(z)
    rx, ry = rankdata(x[m]), rankdata(y[m])
    rho = float(np.corrcoef(rx, ry)[0, 1])
    Z = np.column_stack([np.ones(m.sum()), *[rankdata(z[m]) for z in controls]])

    def resid(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    return rho, float(np.corrcoef(resid(rx), resid(ry))[0, 1]), int(m.sum())


def exposure_seconds(s: pd.Series) -> pd.Series:
    """EXIF exposure time such as "1/250" or "0.5" in seconds; NaN if unreadable."""
    def parse(x):
        try:
            if isinstance(x, str) and "/" in x:
                a, b = x.split("/")
                return float(a) / float(b)
            return float(x)
        except (TypeError, ValueError, ZeroDivisionError):
            return np.nan
    return s.map(parse)


def build_features(raw_dir: Path, photo_ids, photos: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The 21 metadata features, one row per photo, and each photo's photographer."""
    ids = pd.Index(list(photo_ids), name="photo_id")
    p = photos.set_index("photo_id").reindex(ids)
    meta = photo_metadata(photos, ids)
    num = lambda c: pd.to_numeric(p[c], errors="coerce")  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        F = pd.DataFrame(index=ids)
        F["log_aspect(w/h)"] = np.log(num("photo_aspect_ratio"))
        F["megapixels"] = meta["width"] * meta["height"] / 1e6
        F["log_views"] = np.log10(meta["views"] + 1)
        F["log_downloads"] = np.log10(meta["downloads"] + 1)
        F["download_rate"] = np.log10((meta["downloads"] + 1) / (meta["views"] + 1))
        F["log_iso"] = np.log(num("exif_iso"))
        F["aperture"] = num("exif_aperture_value")
        F["log_focal"] = np.log(num("exif_focal_length"))
        F["log_exposure"] = np.log(exposure_seconds(p["exif_exposure_time"]))
    F = F.replace([np.inf, -np.inf], np.nan)
    F["submitted_year"] = meta["upload_year"]
    F["has_description"] = p["photo_description"].notna().astype(float)
    F["has_location"] = p["photo_location_latitude"].notna().astype(float)
    F["abs_latitude"] = num("photo_location_latitude").abs()
    F["photographer_n_photos"] = np.log(
        p.groupby("photographer_username")["photo_url"].transform("count"))

    # Dominant colors: coverage-weighted mean RGB per photo.
    col = pd.concat(pd.read_csv(f, sep="\t", dtype={"photo_id": str}, keep_default_na=False,
                                na_values=[""]) for f in find_files(raw_dir, "colors"))
    col = col[col["photo_id"].isin(ids)]
    w = col["coverage"].astype(float)
    weighted = pd.DataFrame({c: col[c].astype(float) * w for c in ["red", "green", "blue"]})
    weighted["w"], weighted["photo_id"] = w, col["photo_id"]
    g = weighted.groupby("photo_id").sum()
    rgb = g[["red", "green", "blue"]].div(g["w"], axis=0).reindex(ids) / 255
    mx, mn = rgb.max(axis=1), rgb.min(axis=1)
    F["brightness"] = mx
    F["saturation"] = (mx - mn) / mx.replace(0, np.nan)
    F["warmth(r-b)"] = rgb["red"] - rgb["blue"]

    # When photos were saved to (non-topic) collections.
    coll = pd.concat(pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False, na_values=[""],
                                 usecols=["photo_id", "photo_collected_at", "collection_type"])
                     for f in find_files(raw_dir, "collections"))
    coll = coll[(coll["collection_type"] != "topic") & coll["photo_id"].isin(ids)]
    month = pd.to_datetime(coll["photo_collected_at"], format="ISO8601", utc=True,
                           errors="coerce").dt.month
    coll = coll.assign(yr=decimal_year(coll["photo_collected_at"].to_numpy()),
                       oct=(month == 10).astype(float).to_numpy(),
                       dec=(month == 12).astype(float).to_numpy())
    gc = coll.groupby("photo_id")
    F["median_collected_year"] = gc["yr"].median().reindex(ids)
    F["share_saved_in_Oct"] = gc["oct"].mean().reindex(ids)
    F["share_saved_in_Dec"] = gc["dec"].mean().reindex(ids)
    F["lag_upload_to_save_yr"] = F["median_collected_year"] - F["submitted_year"]
    return F, p["photographer_username"]


def method_scores(method: str, decomposition_dir: Path, A) -> np.ndarray:
    d = load(decomposition_dir / f"{method}.npz")
    S = d.U * d.s if method == "pca" else degree_adjusted(d, A)
    return S[:, d.nontrivial(N_COMPONENTS)]


def within_group_corr(s: np.ndarray, y: np.ndarray, group: np.ndarray, min_size: int = 5) -> float:
    """Spearman-style correlation after removing each group's mean rank (groups of >= min_size)."""
    df = pd.DataFrame({"s": s, "y": y, "g": group}).dropna()
    df["rs"], df["ry"] = df["s"].rank(), df["y"].rank()
    df = df[df.groupby("g")["s"].transform("size") >= min_size]
    rs = df["rs"] - df.groupby("g")["rs"].transform("mean")
    ry = df["ry"] - df.groupby("g")["ry"].transform("mean")
    return float(np.corrcoef(rs, ry)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    cfg = config_from_args(parser.parse_args())
    out_dir = cfg.results_dir / "era"
    out_dir.mkdir(parents=True, exist_ok=True)

    M = load_matrix(cfg.processed_dir)
    A = M.A
    count = np.asarray(A.sum(axis=1)).ravel().astype(float)
    photos = read_photos(find_photo_files(cfg.raw_dir))
    F, photographer = build_features(cfg.raw_dir, M.photo_ids, photos)
    scores = {m: method_scores(m, cfg.decomposition_dir, A) for m in METHODS}

    lines: list[str] = []
    say = lines.append
    say("EXPLORATORY metadata scan (not planned in advance; ~600 correlations examined)")
    say(f"{len(F.columns)} features x {len(METHODS)} methods x {N_COMPONENTS} components = "
        f"{len(F.columns) * len(METHODS) * N_COMPONENTS} correlations\n")

    # 1. All correlations.
    rows = []
    for method, S in scores.items():
        for k in range(S.shape[1]):
            for f in F.columns:
                rho, prho, n = partial_spearman(F[f].to_numpy(float), S[:, k], count)
                rows.append({"method": method, "component": k + 1, "feature": f,
                             "rho": rho, "partial_rho_given_count": prho, "n": n})
    R = pd.DataFrame(rows)
    R.to_csv(out_dir / "metadata_correlations.csv", index=False)

    say("Feature vs. popularity (Spearman with collection count):")
    for f in F.columns:
        x = F[f].to_numpy(float)
        m = ~np.isnan(x)
        say(f"  {f:24s} {spearmanr(x[m], count[m]).statistic:+.2f}")
    top = R.loc[R["partial_rho_given_count"].abs() >= REPORT_CUTOFF].sort_values(
        "partial_rho_given_count", key=abs, ascending=False)
    say(f"\nCorrelations with |partial rho| >= {REPORT_CUTOFF} ({len(top)} of {len(R)}):")
    say(top.to_string(index=False, float_format="{:+.2f}".format))

    # 2. Upload-date components: is it a few uploaders, or orientation?
    year = F["submitted_year"].to_numpy(float)
    aspect = F["log_aspect(w/h)"].to_numpy(float)
    ph = photographer.to_numpy()
    n_by_photographer = photographer.map(photographer.value_counts()).to_numpy()
    say(f"\nUpload years overall: 5/25/50/75/95th percentiles "
        f"{np.round(np.nanpercentile(year, [5, 25, 50, 75, 95]), 1).tolist()}; "
        f"portrait share {(aspect < 0).mean():.2f}; "
        f"Spearman(aspect, year) {partial_spearman(aspect, year)[0]:+.2f}")
    yr_rows = R[R["feature"] == "submitted_year"].copy()
    yr_rows = yr_rows.reindex(yr_rows["rho"].abs().sort_values(ascending=False).index).head(5)
    say("\nThe 5 components most correlated with upload year:")
    for _, r in yr_rows.iterrows():
        s = scores[r["method"]][:, int(r["component"]) - 1]
        keep = n_by_photographer < PROLIFIC
        rho_small = partial_spearman(year[keep], s[keep])[0]
        within = within_group_corr(s, year, ph)
        _, year_given, _ = partial_spearman(year, s, count, aspect)
        _, aspect_given, _ = partial_spearman(aspect, s, count, year)
        say(f"\n  {r['method']} component {int(r['component'])}: rho {r['rho']:+.2f}; "
            f"without photographers having {PROLIFIC}+ photos {rho_small:+.2f}; "
            f"within photographer {within:+.2f}")
        say(f"    year given count and aspect {year_given:+.2f}; "
            f"aspect given count and year {aspect_given:+.2f}")
        order = np.argsort(s)
        for side, idx in [("+", order[::-1][:EXTREME_N]), ("-", order[:EXTREME_N])]:
            vc = pd.Series(ph[idx]).value_counts()
            say(f"    {side} end ({EXTREME_N} photos): median upload {np.nanmedian(year[idx]):.1f} "
                f"(IQR {np.nanpercentile(year[idx], 25):.1f}-{np.nanpercentile(year[idx], 75):.1f}), "
                f"portrait share {(aspect[idx] < 0).mean():.2f}, {vc.size} photographers, "
                f"largest {vc.index[0]} ({vc.iloc[0]})")

    # 3. Flower photos: saved vs. downloaded at equal collection count.
    flower = scores["svd-reg"][:, FLOWER_COMPONENT - 1]
    dl = F["log_downloads"].to_numpy(float)
    top_f = np.argsort(-flower)[:FLOWER_N]
    rest = np.setdiff1d(np.arange(len(flower)), top_f)
    edges = np.quantile(count, np.linspace(0, 1, 11))
    decile = np.clip(np.digitize(count, edges[1:-1]), 0, 9)
    say(f"\nsvd-reg component {FLOWER_COMPONENT} (flowers): top {FLOWER_N} photos vs. all others, "
        "median downloads ratio within collection-count deciles:")
    for d in range(10):
        t, r_ = top_f[decile[top_f] == d], rest[decile[rest] == d]
        if len(t) >= 10:
            say(f"  decile {d}: {len(t):3d} flower photos, ratio "
                f"{10 ** (np.median(dl[t]) - np.median(dl[r_])):.2f}")
    _, pr, _ = partial_spearman(dl, flower, count, year)
    say(f"  partial Spearman(downloads, flower score | count, upload year) = {pr:+.2f}")

    text = "\n".join(lines) + "\n"
    (out_dir / "explore_metadata.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out_dir / 'metadata_correlations.csv'} and {out_dir / 'explore_metadata.txt'}")


if __name__ == "__main__":
    main()
