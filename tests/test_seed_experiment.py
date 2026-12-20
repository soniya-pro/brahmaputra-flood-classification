"""
Tests for the grouped bootstrap in seed_experiment.py.

Run::

    python tests/test_seed_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics as M                                                        # noqa: E402
from seed_experiment import bootstrap_auc, group_weights, interval, win_matrix  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def test_weighted_auc_matches_explicit_resampling():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 8, 600)
    y = (rng.random(600) < 0.4).astype(int)
    s = np.round(rng.normal(size=600) + y, 1)                  # many ties
    w = rng.integers(0, 4, 8).astype(float)
    U = win_matrix(y, s, g, 8)
    pos = np.bincount(g, weights=y == 1, minlength=8)
    neg = np.bincount(g, weights=y == 0, minlength=8)
    rows = np.repeat(np.arange(600), w[g].astype(int))
    check("weighted AUC equals AUC of the resampled rows",
          np.isclose(w @ U @ w / ((w @ pos) * (w @ neg)), M.roc_auc_score(y[rows], s[rows])))


def test_group_weights():
    w = group_weights(13, 3, 500, np.random.default_rng(0))
    check("every replicate draws 13 groups", (w.sum(axis=1) == 13).all())
    check("groups are drawn equally often", np.abs(w.mean(axis=0) - 1).max() < 0.15)


def test_coverage_and_pairing():
    """Grouped data: the interval must cover the true AUC about 95 % of the time,
    and an interval that ignores the groups must be too narrow."""
    def draw(rng, n_groups):
        g = np.repeat(np.arange(n_groups), 20)
        y = np.tile([0, 1], len(g) // 2)
        effect = rng.normal(size=n_groups)[g]        # each group has its own signal strength
        return g, y, rng.normal(size=len(g)) + y * (0.8 + effect)

    g, y, s = draw(np.random.default_rng(1), 4000)
    truth = M.roc_auc_score(y, s)
    hit, hit_naive, n = 0, 0, 200
    for k in range(n):
        g, y, s = draw(np.random.default_rng(100 + k), 40)
        lo, hi = interval(bootstrap_auc(y, {"m": [s]}, g, 1, 500, 0)["m"])
        hit += lo <= truth <= hi
        lo, hi = interval(bootstrap_auc(y, {"m": [s]}, np.arange(len(y)), 1, 100, 0)["m"])
        hit_naive += lo <= truth <= hi
    check("grouped interval covers the truth", 0.88 <= hit / n <= 0.99, f"{hit / n:.1%}")
    check("sample-level interval is too narrow", hit_naive < hit, f"{hit_naive / n:.1%}")

    a = bootstrap_auc(y, {"m": [s], "same": [s]}, g, 1, 200, 0)
    check("identical models differ by exactly zero", np.allclose(a["m"], a["same"]))


def main():
    for test in (test_weighted_auc_matches_explicit_resampling, test_group_weights,
                 test_coverage_and_pairing):
        test()
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
