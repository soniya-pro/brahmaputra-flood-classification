"""
metrics.py
==========
Classification metrics implemented in pure NumPy.

The pipeline does not depend on scikit-learn, whose compiled parts were blocked
by Windows Smart App Control when it was written.  The functions below follow
the definitions and are compared with ``sklearn.metrics`` in
``tests/test_against_sklearn.py``.
"""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, labels=(0, 1)) -> np.ndarray:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    idx_true = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype="int64")
    for t, p in zip(y_true, y_pred):
        if t in idx_true and p in idx_true:
            cm[idx_true[t], idx_true[p]] += 1
    return cm


def accuracy_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def precision_score(y_true, y_pred) -> float:
    tp = float(((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 1)).sum())
    fp = float(((np.asarray(y_true) == 0) & (np.asarray(y_pred) == 1)).sum())
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall_score(y_true, y_pred) -> float:
    tp = float(((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 1)).sum())
    fn = float(((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 0)).sum())
    return tp / (tp + fn) if (tp + fn) else 0.0


def f1_score(y_true, y_pred) -> float:
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def roc_curve(y_true, scores):
    """Return (fpr, tpr, thresholds)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype="float64")
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.where(np.diff(s))[0]
    threshold_idxs = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(y == 1)[threshold_idxs]
    fps = np.cumsum(y == 0)[threshold_idxs]
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    thresholds = np.r_[np.inf, s[threshold_idxs]]
    return fpr, tpr, thresholds


def roc_auc_score(y_true, scores) -> float:
    """Area under the ROC curve (Mann-Whitney U formulation)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype="float64")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype="float64")
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_ranks_pos = ranks[y == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision_score(y_true, scores) -> float:
    """Average precision, sum of (R_n - R_n-1) * P_n as in scikit-learn."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype="float64")
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    s = s[order]
    # one point per distinct score: tied samples cross a threshold together,
    # otherwise the result depends on the order of the rows
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y == 1)[last]
    fp = np.cumsum(y == 0)[last]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def precision_recall_curve(y_true, scores):
    """Return (precision, recall, thresholds)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype="float64")
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tp = np.cumsum(y == 1)[idx]
    fp = np.cumsum(y == 0)[idx]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    return np.r_[precision, 1.0], np.r_[recall, 0.0], np.r_[s[idx], 0.0]


def brier_score_loss(y_true, scores) -> float:
    y = np.asarray(y_true, dtype="float64")
    s = np.asarray(scores, dtype="float64")
    return float(np.mean((s - y) ** 2))


def log_loss(y_true, scores, eps=1e-12) -> float:
    y = np.asarray(y_true, dtype="float64")
    s = np.clip(np.asarray(scores, dtype="float64"), eps, 1 - eps)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def calibration_table(y_true, scores, n_bins=10):
    """Reliability diagram data: (bin_centre, observed_fraction, count)."""
    y = np.asarray(y_true, dtype="float64")
    s = np.asarray(scores, dtype="float64")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres, observed, counts = [], [], []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        mask = (s >= lo) & (s < hi) if k < n_bins - 1 else (s >= lo) & (s <= hi)
        if mask.sum() == 0:
            continue
        centres.append(0.5 * (lo + hi))
        observed.append(float(y[mask].mean()))
        counts.append(int(mask.sum()))
    return np.array(centres), np.array(observed), np.array(counts)


def summary(y_true, scores, threshold=0.5) -> dict:
    """All metrics for one evaluation set."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype="float64")
    y_pred = (scores >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "n_flood": int(y_true.sum()),
        "flood_fraction": float(y_true.mean()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, scores),
        "log_loss": log_loss(y_true, scores),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, scores)
        out["pr_auc"] = average_precision_score(y_true, scores)
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out
