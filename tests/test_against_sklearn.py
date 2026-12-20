"""
Compares the NumPy metrics and baselines with scikit-learn.

Run::

    python tests/test_against_sklearn.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn import metrics as SK                                  # noqa: E402
from sklearn.linear_model import LogisticRegression                # noqa: E402
from sklearn.neighbors import KNeighborsClassifier                 # noqa: E402

import metrics as M                                                # noqa: E402
from ml_baselines import KNNClassifier, LogisticRegressionND       # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def main():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.3).astype(int)
    continuous = 1 / (1 + np.exp(-(rng.normal(size=3000) + y)))
    for kind, p in (("continuous", continuous), ("tied", np.round(continuous, 1))):
        pred = (p >= 0.5).astype(int)
        for name, ours, ref in (
                ("ROC-AUC", M.roc_auc_score(y, p), SK.roc_auc_score(y, p)),
                ("PR-AUC", M.average_precision_score(y, p), SK.average_precision_score(y, p)),
                ("Brier", M.brier_score_loss(y, p), SK.brier_score_loss(y, p)),
                ("F1", M.f1_score(y, pred), SK.f1_score(y, pred)),
                ("precision", M.precision_score(y, pred), SK.precision_score(y, pred)),
                ("recall", M.recall_score(y, pred), SK.recall_score(y, pred))):
            check(f"{name}, {kind} scores", np.isclose(ours, ref), f"{ours:.6f}")

    X = rng.normal(size=(3000, 4)) + 0.8 * y[:, None] * np.array([1, 0.5, 0, 0])
    ours = LogisticRegressionND(C=1.0, class_weight="balanced", max_iter=800).fit(X, y)
    ref = LogisticRegression(C=1.0, class_weight="balanced").fit(X, y)
    gap = np.abs(ours.predict_proba(X)[:, 1] - ref.predict_proba(X)[:, 1]).max()
    check("logistic regression probabilities", gap < 0.01, f"max gap {gap:.4f}")
    Xq = rng.normal(size=(500, 4))
    gap = np.abs(KNNClassifier(15).fit(X, y).predict_proba(Xq)[:, 1]
                 - KNeighborsClassifier(15, weights="distance").fit(X, y).predict_proba(Xq)[:, 1]).max()
    check("k-NN probabilities", gap < 1e-9)
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
