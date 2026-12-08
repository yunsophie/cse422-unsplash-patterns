"""Visual test: can a photo's cluster be predicted from what the photo looks like?

Pipeline role: used by scripts/visual_test.py, with cluster labels from
scripts/cluster.py and CLIP image embeddings from scripts/embed.py.

A cluster is "visual" if its photos can be told apart from other clusters by
their images alone. One multinomial logistic regression (standardized
embeddings, class_weight="balanced", max_iter=2000) predicts the cluster from
the embedding; 5-fold stratified cross-validation gives an out-of-fold
prediction for every photo. Per cluster, recall is the fraction of its photos
predicted correctly.

Labels use thresholds DECIDED IN ADVANCE (before any results were seen) and
fixed here as constants so they cannot be tuned afterwards:

    visual      the lower end of the 95% bootstrap interval for recall > 0.6
    not visual  the upper end of the interval < 0.3
    mixed       otherwise

  load_embeddings     embeddings aligned to photo_ids.txt, with a mask of the
                      photos that have one (3 have NaN rows)
  out_of_fold_predict cross-validated predictions (standardizing inside each fold)
  bootstrap_interval  95% percentile bootstrap interval for a recall
  visual_label        the rule above
  visual_test         per-cluster table and overall results, including a
                      shuffled-label control (the same classifier on randomly
                      permuted cluster labels)
  confusion_plot      row-normalized confusion matrix
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

#: Decided before the visual test was run; do not change after seeing results.
VISUAL_LOWER = 0.6
NOT_VISUAL_UPPER = 0.3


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


def make_classifier(seed: int = 0):
    """Standardize, then multinomial logistic regression with balanced class weights."""
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000,
                                            random_state=seed))


def out_of_fold_predict(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0,
                        n_jobs: int | None = None) -> np.ndarray:
    """Out-of-fold predictions from stratified k-fold cross-validation."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(make_classifier(seed), X, y, cv=cv, n_jobs=n_jobs)


def bootstrap_interval(correct: np.ndarray, n_boot: int = 1000,
                       rng: np.random.Generator | None = None) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of 0/1 ``correct`` values."""
    rng = rng or np.random.default_rng(0)
    correct = np.asarray(correct, dtype=float)
    if len(correct) == 0:
        return float("nan"), float("nan")
    means = correct[rng.integers(0, len(correct), (n_boot, len(correct)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def visual_label(lo: float, hi: float) -> str:
    """'visual', 'not visual' or 'mixed' from the recall interval (fixed thresholds)."""
    if lo > VISUAL_LOWER:
        return "visual"
    if hi < NOT_VISUAL_UPPER:
        return "not visual"
    return "mixed"


def visual_test(E: np.ndarray, y: np.ndarray, K: int, folds: int = 5, n_boot: int = 1000,
                seed: int = 0, n_jobs: int | None = None):
    """Run the visual test on embeddings E (no NaN rows) and cluster labels y in 0..K-1.

    Returns ``(table, overall, cm)``: one row per cluster (size, recall and its
    95% bootstrap interval, chance level 1/K, recall under the shuffled-label
    control, most-confused cluster and how often, label), overall accuracy and
    balanced accuracy for the real and shuffled labels, and the confusion
    matrix (rows = true cluster).
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pred = out_of_fold_predict(E, y, folds, seed, n_jobs)
    y_shuffled = rng.permutation(y)
    pred_shuffled = out_of_fold_predict(E, y_shuffled, folds, seed, n_jobs)

    cm = confusion_matrix(y, pred, labels=np.arange(K))
    rows = []
    for c in range(K):
        members = y == c
        correct = pred[members] == c
        lo, hi = bootstrap_interval(correct, n_boot, rng)
        others = cm[c].astype(float)
        others[c] = -1
        confused = int(np.argmax(others))
        shuffled_members = y_shuffled == c
        rows.append({
            "cluster": c,
            "n_photos": int(members.sum()),
            "recall": float(correct.mean()),
            "recall_lo": lo,
            "recall_hi": hi,
            "chance": 1.0 / K,
            "recall_shuffled": float((pred_shuffled[shuffled_members] == c).mean()),
            "most_confused_with": confused,
            "confused_share": float(cm[c, confused] / members.sum()),
            "label": visual_label(lo, hi),
        })
    overall = {
        "n_photos": int(len(y)),
        "K": K,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy_shuffled": float(accuracy_score(y_shuffled, pred_shuffled)),
        "balanced_accuracy_shuffled": float(balanced_accuracy_score(y_shuffled, pred_shuffled)),
        "chance": 1.0 / K,
    }
    return pd.DataFrame(rows), overall, cm


def confusion_plot(cm: np.ndarray, path: Path, title: str, names=None) -> None:
    """Save the row-normalized confusion matrix (each row sums to 1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K = cm.shape[0]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    names = names or [str(c) for c in range(K)]
    fig, ax = plt.subplots(figsize=(1.0 * K + 3.5, 0.8 * K + 2.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(K), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(K), names, fontsize=8)
    ax.set_xlabel("predicted cluster (from the image)")
    ax.set_ylabel("true cluster (from collections)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of the true cluster's photos")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
