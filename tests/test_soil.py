"""Soil moisture gaps are filled with the cell's own past.  Run: python tests/test_soil.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_prep as D                                          # noqa: E402

FAILED = []


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILED.append(name)


def test_fill():
    nan = np.nan
    # overpasses: two on day 0, one on day 2, one on day 4; two cells
    sm = np.array([[[0.1, 0.5]], [[0.3, nan]], [[nan, 0.9]], [[0.7, nan]]], "float32")
    out, age = D.fill_soil_gaps(sm, np.array([0, 0, 2, 4]), 6)
    check("overpasses of one day are averaged", np.isclose(out[0, 0, 0], 0.2))
    check("a gap keeps the last value of the same cell",
          np.allclose(out[:, 0, 0], [.2, .2, .2, .2, .7, .7])
          and np.allclose(out[:, 0, 1], [.5, .5, .9, .9, .9, .9]))
    check("age counts the days since that value", age[:, 0, 0].tolist() == [0, 1, 2, 3, 0, 1])
    later = sm.copy()
    later[3] = 99
    check("a later overpass changes no earlier day",
          np.array_equal(D.fill_soil_gaps(later, np.array([0, 0, 2, 4]), 6)[0][:4], out[:4]))


def test_nearest():
    field, axis = np.arange(3.0)[None].repeat(3, 0), np.arange(3.0)
    out = D.nearest_upsample(field, axis, axis, np.array([1.0]), np.array([-0.4, 0.6, 2.4]))
    check("cells beyond the outermost centre take the edge value", out.tolist() == [[0, 1, 2]])


def test_dataset():
    """The stored inputs equal the source file on the day and place of the sample."""
    import json
    import pandas as pd
    data = np.load(D.OUT_DIR / "dataset.npz")["temporal_raw"][:, :, 2]
    s = pd.read_csv(D.OUT_DIR / "samples.csv", parse_dates=["date"])
    days, values, lat, lon = D.load_soil_moisture_daily()
    ok = True
    for k in np.random.default_rng(0).integers(0, len(s), 300):
        j, i = np.abs(lat - s["lat"][k]).argmin(), np.abs(lon - s["lon"][k]).argmin()
        d = days.get_loc(s["date"][k])
        ok &= np.allclose(data[k], values[d - 6:d + 1, j, i], atol=1e-6)
    check("300 stored series match the source", ok)
    age = json.loads((D.OUT_DIR / "data_quality.json").read_text())["soil_moisture_age_days"]
    check("no value is older than a week", age["max"] <= 7)
    print("       ", age)


if __name__ == "__main__":
    for test in (test_fill, test_nearest, test_dataset):
        test()
    print("ALL TESTS PASSED" if not FAILED else f"FAILED: {FAILED}")
    raise SystemExit(bool(FAILED))
