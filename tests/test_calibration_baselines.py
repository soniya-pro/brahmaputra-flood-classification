"""
Tests for probability calibration, threshold selection and the reference
baselines.

Run::

    python tests/test_calibration_baselines.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnn_lstm_model import platt_scale, select_threshold       # noqa: E402
import metrics as M                                             # noqa: E402
from ml_baselines import CellClimatology, persistence_scores    # noqa: E402
from numpy_dl import sigmoid                                    # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def test_platt_recovers_known_parameters():
    rng = np.random.default_rng(0)
    z = rng.normal(size=50_000) * 2
    y = (rng.random(len(z)) < sigmoid(0.7 * z - 1.2)).astype(int)
    a, b = platt_scale(z, y)
    check("platt recovers a=0.7, b=-1.2", abs(a - 0.7) < 0.04 and abs(b + 1.2) < 0.04,
          f"a={a:.3f} b={b:.3f}")
    p = sigmoid(a * z + b)
    check("calibrated mean equals the flood rate", abs(p.mean() - y.mean()) < 1e-3)


def test_platt_separable_and_single_class():
    z = np.r_[-np.arange(1.0, 21.0), np.arange(1.0, 21.0)]
    a, b = platt_scale(z, (z > 0).astype(int))
    check("platt is finite on separable data", np.isfinite([a, b]).all() and a > 0, f"a={a:.3f}")
    try:
        platt_scale(z, np.ones(len(z)))
        check("platt rejects a single class", False)
    except ValueError:
        check("platt rejects a single class", True)


def test_threshold():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.90, 0.91, 0.92, 0.96, 0.97])     # all above the old 0.05-0.95 grid's reach
    for criterion in ("f1", "balanced_accuracy"):
        t = select_threshold(y, p, criterion)
        check(f"{criterion} threshold separates the classes", t == 0.96, f"t={t}")


def test_climatology():
    cells = np.array([[1, 1], [1, 1], [1, 2], [1, 2]])
    model = CellClimatology().fit(cells, [1, 0, 1, 1])
    query = np.array([[1, 1], [1, 2], [9, 9]])
    check("climatology frequencies and prior",
          np.allclose(model.predict_proba(query), [0.5, 1.0, 0.75]))
    check("climatology reports unseen cells", model.seen(query).tolist() == [True, True, False])


def test_persistence_uses_the_past_only():
    cells = np.array([[1, 1]] * 5 + [[2, 2]])
    dates = np.array(["2024-10-01", "2024-10-02", "2024-10-02", "2024-10-03",
                      "2024-12-01", "2024-10-03"])
    out = persistence_scores(cells, dates, [1, 0, 1, 1, 0, 1])
    expected = [np.nan, 1.0, 1.0, 0.5, np.nan, np.nan]
    check("persistence: earlier dates only, sensors averaged, age limit",
          np.allclose(out, expected, equal_nan=True), str(out))


def test_pr_auc_with_tied_scores():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    const = np.full(len(y), 0.7)
    check("PR-AUC of a constant equals the flood rate",
          np.isclose(M.average_precision_score(y, const), y.mean()))
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.9])
    order = np.random.default_rng(0).permutation(len(y))
    check("PR-AUC does not depend on row order",
          np.isclose(M.average_precision_score(y, s),
                     M.average_precision_score(y[order], s[order])))


def main():
    for test in (test_platt_recovers_known_parameters, test_platt_separable_and_single_class,
                 test_threshold, test_climatology, test_persistence_uses_the_past_only,
                 test_pr_auc_with_tied_scores):
        test()
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
