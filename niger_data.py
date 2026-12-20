"""
niger_data.py
=============
Build the Niger dataset used by flood_experiment.py: five floods (2018-19,
2019, 2020, 2022, 2024) seen by VIIRS, with Sentinel-2 as a second sensor.
Sentinel-2 pixels on normal water are left out, see RiverMap in data_prep.py.

The distance to the river is computed once per held-out flood, from the VIIRS
normal water of the other four, and is filled in by flood_experiment.load_fold.

Classes, cell rules and features are those of data_prep.py.  Differences:

* A VIIRS file is a composite of five days, so files one day apart repeat
  each other.  Only windows that do not overlap are used.
* The box has about 146,000 cells, around 1 % of them flooded.  Every map
  contributes at most N_FLOOD flooded and N_DRY dry cells, drawn at random.
  ROC-AUC does not depend on the class ratio, so it still estimates the value
  for all cells.  The labels of all cells are kept for the climatology.

Needs, in eo4flood_basins/Niger (Zenodo 10.5281/zenodo.21699983, Niger.zip):
From S2, From VIIRS and the CHIRPS and SMAP files.

Run:  python niger_data.py
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data_prep as D

ROOT = D.BASE_DIR / "eo4flood_basins" / "Niger"
OUT = D.BASE_DIR / "clean_graphs" / "niger"
LAT0, LAT1, LON0, LON1 = 1150, 1600, 30, 365          # hundredths of a degree
N_FLOOD, N_DRY = 200, 600
WINDOW = 5                                            # days in a VIIRS composite
STRIDE = {"S1": 1, "S2": 3, "VIIRS": 3}               # VIIRS pixels are 375 m
UNREADABLE = {"20190106"}                             # broken in the archive


def flood_of(day):
    """Flood season: the one of 2018-19 runs from December to March."""
    return 2018 if day < pd.Timestamp("2019-04-01") else day.year


def read_strided(path, stride=3):
    """(values, latitude of the rows, longitude of the columns), thinned."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        dx, dy = im.tag_v2[33550][:2]
        x0, y0 = im.tag_v2[33922][3:5]
        a = np.asarray(im)[stride // 2::stride, stride // 2::stride]
    lat = y0 - (np.arange(a.shape[0]) * stride + stride // 2 + 0.5) * dy
    lon = x0 + (np.arange(a.shape[1]) * stride + stride // 2 + 0.5) * dx
    return a, lat, lon


def label_map(path, source, river_map, stride=None):
    """(flood cells, dry cells, flooded area fraction) on the Niger grid."""
    a, lat, lon = read_strided(path, stride or STRIDE[source])
    if source != "VIIRS":
        a = np.where(river_map.land(lat, lon), a, D.NOT_OBSERVED)
    j = np.floor(lat / D.ANALYSIS_RES).astype(int) - LAT0
    i = np.floor(lon / D.ANALYSIS_RES).astype(int) - LON0
    nj, ni = LAT1 - LAT0, LON1 - LON0
    rows, cols = (j >= 0) & (j < nj), (i >= 0) & (i < ni)
    i = i[cols]
    count = {"flood": np.zeros((nj, ni)), "dry": np.zeros((nj, ni))}
    for row in np.flatnonzero(rows):
        line = a[row][cols]
        for kind, classes in D.FLOOD_CLASSES[source].items():
            for c in classes:
                count[kind][j[row]] += np.bincount(i[line == c], minlength=ni)
    valid = count["flood"] + count["dry"]
    per_cell = D.ANALYSIS_RES ** 2 / ((lon[1] - lon[0]) * (lat[0] - lat[1]))
    seen = valid / per_cell >= D.MIN_VALID_FRACTION
    edge = D.PATCH // 2                   # the input patch must lie inside the grid
    seen[:edge] = seen[-edge:] = False
    seen[:, :edge] = seen[:, -edge:] = False
    share = count["flood"] / np.maximum(valid, 1)
    return (seen & (share >= D.FLOOD_FRACTION_THRESHOLD), seen & (count["flood"] == 0),
            float(count["flood"].sum() / max(valid.sum(), 1)))


def river_map(paths):
    return D.RiverMap(paths, read=read_strided)


def list_maps():
    rows = []
    for source in ("VIIRS", "S2"):
        last = pd.Timestamp(0)
        files = {re.search(r"nigr_(\d{8})_", p.name)[1]: p
                 for p in sorted((ROOT / f"From {source}").rglob("*.tif"))}
        for day, path in sorted(files.items()):
            date = pd.Timestamp(day)
            if source == "VIIRS":
                if day in UNREADABLE or (date - last).days < WINDOW:
                    continue
                last = date
            rows.append({"date": date, "source": source, "flood": flood_of(date), "path": path})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    maps = list_maps()
    viirs = maps[maps["source"] == "VIIRS"]
    seasons = sorted(viirs["flood"].unique())
    with ProcessPoolExecutor(3) as pool:
        rivers = dict(zip([None, *seasons], pool.map(
            river_map, [list(viirs["path"][viirs["flood"] != f]) for f in [None, *seasons]])))
    cache = OUT / "label_maps.npz"        # delete it after changing a label rule
    if cache.exists():
        c = np.load(cache)
        labels = list(zip(c["flooded"], c["dry"], c["area"]))
    else:
        with ProcessPoolExecutor(3) as pool:
            labels = list(pool.map(label_map, maps["path"], maps["source"],
                                   [rivers[None]] * len(maps)))
        np.savez_compressed(cache, flooded=[f for f, _, _ in labels],
                            dry=[d for _, d, _ in labels], area=[a for _, _, a in labels])
    maps["cells_flooded"] = [int(f.sum()) for f, _, _ in labels]
    maps["cells_dry"] = [int(d.sum()) for _, d, _ in labels]
    maps["flooded_area"] = [a for _, _, a in labels]
    # the 0.5 % area rule of data_prep.py is for boxes drawn around a flood; in
    # this far larger box it would remove almost every map
    maps["usable"] = (maps["cells_flooded"] >= 20) & (maps["cells_dry"] >= 20)
    print(maps.drop(columns="path").to_string())
    maps.assign(file=[p.name for p in maps["path"]]).drop(columns="path").to_csv(
        OUT / "events.csv", index=False)

    import xarray as xr
    D.BASIN, D.SOIL_DIR, D.FLOOD_DIR, D.CACHE_DIR = "nigr", ROOT, ROOT, OUT
    with xr.open_dataset(ROOT / "EO4FLOOD_Precipitation_CHIRPS_nigr.nc") as ds:
        lat, lon = ds["lat"].values.astype(float), ds["lon"].values.astype(float)
        js = np.flatnonzero((lat > LAT0 / 100 - 0.2) & (lat < LAT1 / 100 + 0.2))
        is_ = np.flatnonzero((lon > LON0 / 100 - 0.2) & (lon < LON1 / 100 + 0.2))
        rain = ds[["Precipitation"]].isel(latitude=slice(js[0], js[-1] + 1),
                                          longitude=slice(is_[0], is_[-1] + 1)).load()
        rain_dates = pd.DatetimeIndex(ds["time"].values)
    lat, lon = lat[js], lon[is_]
    soil_dates, soil, soil_lat, soil_lon = D.load_soil_moisture_daily()
    lat_vec = (np.arange(LAT0, LAT1) + 0.5) / 100
    lon_vec = (np.arange(LON0, LON1) + 0.5) / 100
    distance = np.stack([D.distance_to_river_km(lat_vec, lon_vec, rivers[f].points())
                         for f in seasons])

    rng = np.random.default_rng(0)
    spatial, temporal, rows = [], [], []
    for k in np.flatnonzero(maps["usable"]):
        ev = maps.iloc[k]
        pick = []
        for mask, n, y in ((labels[k][0], N_FLOOD, 1), (labels[k][1], N_DRY, 0)):
            cells = np.argwhere(mask)
            cells = cells[rng.permutation(len(cells))[:n]]
            pick.append(np.column_stack([cells, np.full(len(cells), y)]))
        j, i, y = np.concatenate(pick).T
        tf, pf = D.build_date_features(ev["date"].date(), rain, lat, lon, rain_dates, soil_dates,
                                       soil, soil_lat, soil_lon, distance[0], lat_vec, lon_vec)
        temporal.append(np.stack([tf[n][:, j, i].T for n in ("rain_1d", "rain_3d", "soil_moisture")], 2))
        spatial.append(np.stack([D.extract_patches(pf[n], j, i)
                                 for n in ("rain_7d", "soil_moisture")], 1))
        rows.append(pd.DataFrame({"date": ev["date"].date(), "source": ev["source"],
                                  "flood": ev["flood"], "cell_j": j, "cell_i": i, "label": y}))
    spatial, temporal = np.concatenate(spatial).astype("f4"), np.concatenate(temporal).astype("f4")
    samples = pd.concat(rows, ignore_index=True)
    if not (np.isfinite(spatial).all() and np.isfinite(temporal).all()):
        raise SystemExit("non-finite input values")
    keep = np.flatnonzero(maps["usable"] & (maps["source"] == "VIIRS"))
    np.savez_compressed(OUT / "dataset.npz", spatial_raw=spatial, temporal_raw=temporal,
                        labels=samples["label"].to_numpy("f4"),
                        distance=distance, distance_without=np.array(seasons),
                        map_flood=np.stack([labels[k][0] for k in keep]),
                        map_dry=np.stack([labels[k][1] for k in keep]),
                        map_season=maps["flood"].to_numpy()[keep])
    samples.to_csv(OUT / "samples.csv", index=False)
    # made from these inputs by the discharge scripts, which build them again
    for name in ("weather_fields.npz", "all_windows.npz", "all_windows_weather.npz"):
        (OUT / name).unlink(missing_ok=True)
    print(samples.groupby(["source", "flood"])["label"].agg(["size", "sum"]))
    print("rain mm/day", temporal[..., 0].mean(), "soil", temporal[..., 2].mean(),
          "median distance km", np.median(distance, axis=(1, 2)))


if __name__ == "__main__":
    main()
