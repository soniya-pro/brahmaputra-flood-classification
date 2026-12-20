"""
Tests for niger_data.py and flood_experiment.py.

Run after both::

    python tests/test_floods.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_prep as D                                            # noqa: E402
import flood_experiment as X                                     # noqa: E402
import niger_data as N                                           # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def test_reader_matches_data_prep():
    """Same labels as data_prep.py on a Brahmaputra map of each sensor."""
    saved = N.LAT0, N.LAT1, N.LON0, N.LON1
    N.LAT0, N.LAT1, N.LON0, N.LON1 = 2540, 2600, 8950, 8995
    lat = (np.arange(N.LAT0, N.LAT1) + 0.5) / 100
    lon = (np.arange(N.LON0, N.LON1) + 0.5) / 100
    river = D.RiverMap(D.viirs_paths())
    try:
        for source in ("S1", "VIIRS"):
            path = next(D.FLOOD_DIR.rglob(f"*{source}*braa_20241008_*.tif"))
            flood, dry, _ = N.label_map(path, source, river, stride=1)
            nf, nv, expected = D.aggregate_raster_to_grid(path, source, lat, lon, river)
            seen = nv / expected >= D.MIN_VALID_FRACTION
            ref_flood = seen & (nf / np.maximum(nv, 1) >= D.FLOOD_FRACTION_THRESHOLD)
            ref_dry = seen & (nf == 0)
            same = (flood == ref_flood).all() and (dry == ref_dry).all()
            check(f"{source} labels equal data_prep.py", bool(same), f"{flood.sum()} flooded cells")
            if source == "VIIRS":
                f3, d3, _ = N.label_map(path, source, river)
                both = (f3 | d3) & (flood | dry)
                check("reading every third VIIRS pixel changes under 2 % of the labels",
                      (f3 != flood)[both].mean() < 0.02, f"{(f3 != flood)[both].mean():.2%}")
    finally:
        N.LAT0, N.LAT1, N.LON0, N.LON1 = saved


def test_samples():
    _, _, y, s = X.load()
    v = s[s["source"] == "VIIRS"]
    dates = pd.to_datetime(pd.Series(v["date"].unique())).sort_values()
    check("VIIRS windows do not overlap", dates.diff().dropna().dt.days.min() >= N.WINDOW)
    check("no duplicated sample", not s.duplicated(["date", "source", "cell_j", "cell_i"]).any())
    data = np.load(X.DIR / "dataset.npz")
    check("labels match samples.csv", np.array_equal(y, s["label"]))
    keys = sorted(v["date"].unique())
    ok = all(np.array_equal(data["map_flood"][k][g["cell_j"], g["cell_i"]], g["label"] == 1)
             for k, g in ((keys.index(d), g) for d, g in v.groupby("date")))
    check("samples match the complete maps", ok)
    for k, f in enumerate(data["distance_without"]):
        raw = X.load_fold(int(f))[0][:, 2, 2, 2]
        check(f"distance channel of fold {f} belongs to the cell", np.allclose(
            raw, np.log1p(data["distance"][k])[s["cell_j"], s["cell_i"]], atol=1e-5))


def test_river_map():
    """A made-up tile: river in the west, flood beside it, land in the east."""
    lat, lon = (30000 - np.arange(48) - 0.5) / 1200, (12000 + np.arange(48) + 0.5) / 1200
    a = np.full((48, 48), 17, "uint8")
    a[:, :10], a[:, 10:20], a[:5] = D.NORMAL_WATER, 200, 30
    river = D.RiverMap(["x"], read=lambda p: (a, lat, lon))
    land = river.land(lat, lon)
    check("river and unseen pixels are not land", not land[:, :10].any() and not land[:5].any())
    check("flooded and dry pixels are land", bool(land[5:, 10:].all()))
    check("outside the map nothing is land", not river.land(lat + 1, lon).any())
    check("river points lie on the river", river.points()[:, 0].max() < lon[10])


def test_held_out_flood_is_not_used():
    data = np.load(X.DIR / "dataset.npz")
    for f in X.NAMES:
        use = data["map_season"] != f
        flooded = data["map_flood"][use].sum(0)
        n = flooded + data["map_dry"][use].sum(0)
        got = X.full_climatology(f)
        check(f"climatology for {X.NAMES[f]} uses the other floods only",
              np.allclose(got[n > 0], (flooded / np.maximum(n, 1))[n > 0]))
    _, _, _, s = X.load()
    year = pd.to_datetime(s["date"]).dt.year
    check("one flood per season", (s["flood"][year == 2020] == 2020).all()
          and set(year[s["flood"] == 2018]) == {2018, 2019})


def main():
    for test in (test_river_map, test_reader_matches_data_prep, test_samples, test_held_out_flood_is_not_used):
        test()
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
