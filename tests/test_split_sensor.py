"""
Tests for split_experiment.py, sensor_experiment.py and experiment_common.py.

Run::

    python tests/test_split_sensor.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment_common as E                                    # noqa: E402
import metrics as M                                              # noqa: E402
from sensor_experiment import cohen_kappa, matched_rows          # noqa: E402
from split_experiment import make_folds                          # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def test_folds():
    _, _, y, s = E.load()
    pool = np.flatnonzero((s["source"] != "S2").to_numpy())
    unit = {"random": None, "date": "date", "space": "block", "event": "year"}
    for design in ("random", "date", "space", "event", "event+space"):
        for k in ((2, 5) if design in ("random", "date", "space") else (2,)):
            folds = make_folds(design, s, pool, k, np.random.default_rng(0))
            tested = np.sort(np.concatenate([te for _, te in folds]))
            ok = np.array_equal(tested, pool)
            for tr, te in folds:
                ok &= not set(tr) & set(te)
                units = ["year", "block"] if design == "event+space" else [unit[design]]
                for u in units:
                    if u:
                        ok &= not set(s[u].iloc[tr]) & set(s[u].iloc[te])
                if design == "date":
                    ok &= s["year"].iloc[tr].nunique() == 2
            check(f"{design}, k={k}: every row tested once, nothing shared", bool(ok))


def test_sentinel2_labels():
    """Pixel values follow README_FloodExtent.txt of the dataset."""
    from data_prep import FLOOD_CLASSES
    check("Sentinel-2 cloud class is not a label",
          3 not in FLOOD_CLASSES["S2"]["flood"] | FLOOD_CLASSES["S2"]["dry"])
    check("VIIRS normal water (99) is not a label",
          99 not in FLOOD_CLASSES["VIIRS"]["flood"] | FLOOD_CLASSES["VIIRS"]["dry"])
    check("both Sentinel-1 flood values count as flood", FLOOD_CLASSES["S1"]["flood"] == {1, 2})
    _, _, y, s = E.load()
    check("external set holds no Sentinel-2 sample of the training flood",
          not ((s["source"] == "S2") & (s["year"] == 2020)).any())
    # no shared date is left, so the scene of 15 October is compared with the
    # last VIIRS window, which starts on 12 October
    near = s.assign(date=s["date"].replace("2024-10-12", "2024-10-15"))
    a, b = matched_rows(near, "S2", "VIIRS", "2024-10-15")
    conflict = (y[a] != y[b]).mean()
    check("Sentinel-2 and the nearest VIIRS map agree", len(a) > 100 and conflict < 0.1,
          f"{conflict:.1%} of {len(a)} conflict")


def test_within_fold_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.round(rng.normal(size=400) + y, 1)
    one = np.zeros(400, int)
    folds = rng.integers(0, 2, 400)
    g = rng.integers(0, 10, 400)
    point, _ = E.fold_auc_bootstrap(
        y, {"one": [(s, one)], "shifted": [(s + 100 * folds, folds)],
            "const": [(folds * 0.3, folds)]}, g, 1, 50)
    check("one fold gives the ordinary ROC-AUC", np.isclose(point["one"], M.roc_auc_score(y, s)))
    w = [((y[folds == f] == 1).sum() * (y[folds == f] == 0).sum()) for f in (0, 1)]
    expected = np.average([M.roc_auc_score(y[folds == f], s[folds == f]) for f in (0, 1)], weights=w)
    check("a score offset between folds has no effect", np.isclose(point["shifted"], expected))
    check("a constant per fold scores 0.5", np.isclose(point["const"], 0.5))


def test_normalisation_uses_training_rows_only():
    x = np.arange(24, dtype="float32").reshape(4, 3, 2)
    z = E.normalise(x, np.array([0, 1]), 2)
    check("training rows have mean 0 and SD 1",
          np.allclose(z[:2].mean(axis=(0, 1)), 0, atol=1e-6) and
          np.allclose(z[:2].std(axis=(0, 1)), 1, atol=1e-6))
    x2 = x.copy()
    x2[2:] = 1e6
    check("held-out rows do not influence it", np.allclose(E.normalise(x2, np.array([0, 1]), 2)[:2], z[:2]))


def test_test_labels_are_not_used():
    _, _, y, s = E.load()
    rng = np.random.default_rng(0)
    tr = rng.choice(np.flatnonzero((s["year"] == 2020).to_numpy()), 400, replace=False)
    te = rng.choice(np.flatnonzero((s["year"] == 2024).to_numpy()), 200, replace=False)
    a = {**E.fit_predict("classical", tr, te, 0), **E.fit_predict("hybrid", tr, te, 0, 2)}
    original = y[te].copy()
    y[te] = 1 - original
    b = {**E.fit_predict("classical", tr, te, 0), **E.fit_predict("hybrid", tr, te, 0, 2)}
    y[te] = original
    check("flipping the test labels changes no prediction",
          all(np.array_equal(a[m], b[m]) for m in a))


def test_agreement():
    check("kappa of a known table",
          np.isclose(cohen_kappa([1] * 20 + [1] * 5 + [0] * 10 + [0] * 15,
                                 [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15), 0.4))
    s = pd.DataFrame({"date": ["d1", "d1", "d2", "d1"], "source": ["S1", "VIIRS", "VIIRS", "VIIRS"],
                      "cell_j": [1, 1, 1, 1], "cell_i": [1, 2, 1, 1]})
    a, b = matched_rows(s, "S1", "VIIRS")
    check("cells match on date and position", a.tolist() == [0] and b.tolist() == [3])


def main():
    for test in (test_folds, test_sentinel2_labels, test_within_fold_auc, test_normalisation_uses_training_rows_only,
                 test_test_labels_are_not_used, test_agreement):
        test()
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
