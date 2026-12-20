"""
Checks of discharge_experiment.py.  Needs niger_data.py and the discharge files.

    python tests/test_discharge.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import discharge_experiment as Q                          # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILED.append(name)


def test_timing_score():
    # cell 0: flooded date above both dry dates; cell 1: below; cell 2 never changes
    y = np.array([1, 0, 0, 1, 0, 1, 1], bool)
    score = np.array([.9, .1, .2, .3, .8, .5, .6])
    cell = np.array([0, 0, 0, 1, 1, 2, 2])
    good, total = Q.timing_pairs(y, score, cell, 3)
    check("pairs are counted within a cell", good.tolist() == [2, 0, 0] and total.tolist() == [2, 1, 0])
    good, total = Q.timing_pairs(y, np.array([.4] * 3 + [.7] * 2 + [.1] * 2), cell, 3)
    check("a fixed map scores 0.5", good.sum() / total.sum() == 0.5)
    rng = np.random.default_rng(0)
    y, s, c = rng.random(400) < .3, rng.random(400), np.zeros(400, int)
    good, total = Q.timing_pairs(y, s, c, 1)
    check("one cell gives the usual ROC-AUC", np.isclose(good[0] / total[0], roc_auc_score(y, s)))


def test_binned_auc():
    rng = np.random.default_rng(1)
    y = rng.random(20_000) < .1
    s = rng.normal(size=len(y)) + y
    wet, dry = Q.block_counts(y, s, rng.integers(0, 30, len(y)), 30)
    auc = Q.auc_of_counts(wet.sum(0)[None], dry.sum(0)[None])[0]
    check("binned ROC-AUC equals scikit-learn", abs(auc - roc_auc_score(y, s)) < 1e-3)


def test_discharge_window():
    import xarray as xr
    path = next((Q.N.ROOT / "River_Discharge/River_Discharge_mmMerged").glob("*_1234150_*.nc"))
    with xr.open_dataset(path) as ds:
        raw = pd.Series(ds["Q"].values, pd.DatetimeIndex(ds["time"].values))
    raw = raw.asfreq("D").ffill(limit=10)
    dates = Q.load()[0]
    q = Q.discharge(dates)
    want = [raw[d - pd.Timedelta(days=6):d].mean() for d in dates]
    check("discharge is the mean of the seven days up to the date", np.allclose(q[:, 2], want, rtol=1e-5))
    check("no gap at any gauge or date", bool(np.isfinite(q).all()))


def test_weather_matches_samples():
    s = pd.read_csv(Q.X.DIR / "samples.csv", parse_dates=["date"])
    z = np.load(Q.X.DIR / "dataset.npz")
    dates, flooded, dry, _, _ = Q.load()
    f = np.load(Q.FIELDS)["fields"]
    rows = np.flatnonzero(s["source"] == "VIIRS")[::50]
    k = np.array([dates.index(d) for d in s["date"].iloc[rows]])
    j, i = s["cell_j"].to_numpy()[rows], s["cell_i"].to_numpy()[rows]
    check("weather equals that of niger_data.py",
          np.allclose(f[k, 0, j, i], z["spatial_raw"][rows, 0, 2, 2], rtol=1e-4)
          and np.allclose(f[k, 3, j, i], z["temporal_raw"][rows, -1, 2], rtol=1e-4))
    y = s["label"].to_numpy()[rows] == 1
    check("labels and dates belong together", bool((flooded[k, j, i] == y).all() and (dry[k, j, i] == ~y).all()))


def test_checks():
    import json
    import discharge_checks as C
    rng = np.random.default_rng(2)
    y, s, c = rng.random(600) < .3, rng.random(600).round(1), rng.integers(0, 40, 600)
    day = rng.integers(0, 30, 600)
    a, b = Q.timing_pairs(y, s, c, 40), C.pairs(y, s, c, day, 40, 0)
    check("pairs without a minimum gap equal the main score",
          np.allclose(a[0], b[0]) and np.allclose(a[1], b[1]))
    good, total = C.pairs(np.array([1, 0, 0], bool), np.array([.5, .1, .9]), np.zeros(3, int),
                          np.array([10, 6, 5]), 1, 5)
    check("dates closer than five days are not compared", (good[0], total[0]) == (0, 1))
    first = json.loads((Q.X.DIR / "discharge_experiment.json").read_text())
    again = json.loads((Q.X.DIR / "discharge_checks.json").read_text())["main"]["timing"]
    check("the checks reproduce the main result", all(
        np.isclose(again[f"{m}: {k}"][f]["mean"], first[f]["timing"][f"{m}: + {k}"]["mean"], atol=1e-6)
        for m in Q.MODELS for k in ("weather", "discharge", "both") for f in Q.X.NAMES.values()))


if __name__ == "__main__":
    for test in (test_timing_score, test_binned_auc, test_discharge_window, test_weather_matches_samples,
                 test_checks):
        test()
    print("ALL TESTS PASSED" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(bool(FAILED))
