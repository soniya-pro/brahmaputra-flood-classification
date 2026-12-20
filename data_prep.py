"""
data_prep.py
============
Brahmaputra River flood susceptibility - dataset construction.

The script builds a *leakage-free* machine-learning dataset from the EO4FLOOD
Brahmaputra archive (Zenodo DOI 10.5281/zenodo.21699983):

  water_level/water_level_at_VS/*.nc  satellite altimetry water levels
                                       (285 DAHITI stations, 1995-2025)
  Precipitation/EO4FLOOD_Precipitation_CHIRPS_braa.nc
                                       daily CHIRPS rainfall (0.05 deg)
  soil_moisture/EO4FLOOD_soil_moisture_SMAP_braa.nc
                                       daily SMAP soil moisture (0.2-0.26 deg)
  River_Discharge/River_Discharge_mmMerged/*.nc
                                       daily discharge at 65 gauging stations
  Flood_extent/**/*.tif                EO4FLOOD flood extent products
                                       (Sentinel-1 30 m, Sentinel-2 10 m,
                                       VIIRS 30 m)

Method
------
* A regular 0.01 degree analysis grid (about 1.1 km) is defined over the
  CHIRPS domain.
* Every EO4FLOOD flood-extent raster is aggregated onto that grid, giving a
  *flooded pixel fraction* and a *valid pixel fraction* per cell and date.
  Cells are labelled flooded (1) when at least 20 % of the observed pixels in
  the cell are classified as flooded, not flooded (0) when the cell is
  observed but contains no flooded pixel, and are discarded otherwise.
* Predictors are *only* antecedent hydro-meteorological variables (rainfall,
  antecedent soil moisture) plus a static distance-to-river covariate derived
  from the observed river network.  The flood observation itself is never
  used as an input, which removes the target leakage of the earlier version
  of this project.
* Each sample holds a 7-day antecedent time series (LSTM branch) and a 5x5
  spatial patch of the antecedent fields (CNN branch).

Outputs (clean_graphs/ml_dataset/)
    dataset.npz               spatial + temporal tensors, labels, indices
    normalization_stats.json  z-score statistics fitted on the training split
    events.csv                per-event quality statistics
    data_quality.json         sample counts and split composition
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from geo_io import read_raster  # noqa: E402

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------
WLSRC_DIR = BASE_DIR / "water_level" / "water_level_at_VS"
PRECIP_DIR = BASE_DIR / "Precipitation"
SOIL_DIR = BASE_DIR / "soil_moisture"
DISCHARGE_DIR = BASE_DIR / "River_Discharge" / "River_Discharge_mmMerged"
FLOOD_DIR = BASE_DIR / "Flood_extent"
BASIN = "braa"               # basin code in the EO4FLOOD file names
OUT_DIR = BASE_DIR / "clean_graphs" / "ml_dataset"
CACHE_DIR = BASE_DIR / "clean_graphs" / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_RES = 0.01          # degrees (~1.1 km)
SEQ_LEN = 7                  # antecedent days
PATCH = 5                    # spatial patch edge (cells)
FLOOD_FRACTION_THRESHOLD = 0.20   # cell is flooded when >= 20 % of pixels flood
MIN_VALID_FRACTION = 0.20        # cell must be at least 20 % observed

# The stored rainfall is about 1000 times too large to be mm per day.  The file
# does not mention a factor; this one is inferred (see the paper).
CHIRPS_VALUE_SCALE = 0.001

# Pixel values of the EO4FLOOD flood maps, from README_FloodExtent.txt in
# Notebook.zip (Zenodo 10.5281/zenodo.21699983).  Three points are easy to miss:
# * Sentinel-1: 1 is flooded in one polarisation, 2 flooded in both.
# * Sentinel-2: 2 is any water, the permanent river included; 3 is cloud.
# * VIIRS: 200 is flooded.  The README draws all other values as "non-flooded"
#   and says they include normal open water, cloud and snow.  17, 20 and 30 are
#   vegetation, snow and cloud in Table 2-4 of the NOAA VIIRS flood mapping ATBD
#   (June 2021).  99 traces the river and is read as normal open water.
# Normal water is not flooded land and not dry land, so it is left out for all
# sensors: directly for VIIRS, through RiverMap for Sentinel-1 and -2.
FLOOD_CLASSES = {
    "S1": {"flood": {1, 2}, "dry": {0}},
    "S2": {"flood": {2}, "dry": {1}},
    "VIIRS": {"flood": {200}, "dry": {17}},
}
NORMAL_WATER = 99
NOT_OBSERVED = 255

DAYS_PER_YEAR = 365.2422


# ---------------------------------------------------------------------------
# 1. Water surface elevation (altimetry) - stations + coordinates
# ---------------------------------------------------------------------------
def load_wse_table() -> pd.DataFrame:
    """Return the cleaned altimetry table with station coordinates.

    The per-station NetCDF files carry the DAHITI station identifier and the
    station coordinates as global attributes (``longitude``/``latitude``).
    """
    rows = []
    files = sorted(WLSRC_DIR.rglob("*_water_level_altimetry.nc"))
    for path in files:
        try:
            with xr.open_dataset(path, decode_times=False) as ds:
                if "datetime" not in ds.data_vars or "wse" not in ds.data_vars:
                    continue
                dates = pd.to_datetime(
                    ds["datetime"].values.astype(str),
                    format="%Y-%m-%d %H:%M:%S", errors="coerce")
                wse = ds["wse"].values.astype("float64")
                lon = ds.attrs.get("longitude")
                lat = ds.attrs.get("latitude")
                target = ds.attrs.get("target_name")
            df = pd.DataFrame({"date": dates, "wse": wse})
            df = df.dropna()
            df = df[np.isfinite(df["wse"])]
            df["station"] = path.name.split("_")[1]
            df["lon"] = lon
            df["lat"] = lat
            df["river"] = target
            rows.append(df)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"  [SKIP] {path.name}: {exc}")

    data = pd.concat(rows, ignore_index=True)
    data = data.sort_values(["station", "date"]).reset_index(drop=True)
    print(f"[WSE] {len(data):,} observations | {data['station'].nunique()} stations | "
          f"{data['date'].min():%Y-%m-%d} -> {data['date'].max():%Y-%m-%d}")
    with_coords = data.dropna(subset=["lon", "lat"])
    print(f"[WSE] {with_coords['station'].nunique()} stations carry coordinates")
    return data


# ---------------------------------------------------------------------------
# 2. CHIRPS precipitation
# ---------------------------------------------------------------------------
def load_precip_source():
    """Open the CHIRPS file lazily and return (dataset, lat, lon, dates)."""
    path = PRECIP_DIR / "EO4FLOOD_Precipitation_CHIRPS_braa.nc"
    ds = xr.open_dataset(path)
    ds = ds.load()  # 751 MB in memory, keeps the random access simple
    lat = ds["lat"].values.astype("float64")
    lon = ds["lon"].values.astype("float64")
    dates = pd.DatetimeIndex(ds["time"].values)
    print(f"[CHIRPS] {ds['Precipitation'].shape} | {dates[0]:%Y-%m-%d} -> {dates[-1]:%Y-%m-%d}")
    return ds, lat, lon, dates


def precipitation_series(ds, dates, day_indices) -> np.ndarray:
    """Return precipitation (mm/day) for the requested day indices."""
    arr = ds["Precipitation"].isel(time=day_indices).values.astype("float32")
    arr = arr * CHIRPS_VALUE_SCALE
    return arr


# ---------------------------------------------------------------------------
# 3. SMAP soil moisture
# ---------------------------------------------------------------------------
def load_soil_moisture_daily():
    """Daily SMAP soil moisture on its native grid, for every day of the record.

    SMAP passes over a cell on about two days in three.  On the other days the
    cell keeps its own last value; nothing comes from a later day or, once the
    cell has been observed, from another place.
    """
    path = SOIL_DIR / f"EO4FLOOD_soil_moisture_SMAP_{BASIN}.nc"
    with xr.open_dataset(path) as ds:
        sm = ds["soil_moisture"].values.astype("float32")
        lat = ds["lat"].values.astype("float64")
        lon = ds["lon"].values.astype("float64")
        times = pd.DatetimeIndex(ds["time"].values)

    # the product ends with a block of NaT timestamps - drop them
    good = np.asarray(~pd.isna(times))
    if not good.any():  # pragma: no cover
        raise ValueError("SMAP file contains no valid timestamps")
    sm, observed = sm[good], times[good].normalize()
    days = pd.date_range(observed.min(), observed.max(), freq="D")
    values, age = fill_soil_gaps(sm, days.get_indexer(observed), len(days))
    load_soil_moisture_daily.age = age
    print(f"[SMAP] daily series {values.shape} | {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d}")
    return days, values, lat, lon


def fill_soil_gaps(sm, index, n_days):
    """(daily values, age in days) with gaps filled by the last value of the cell.

    ``index`` is the day of each overpass in ``sm``; overpasses of one day are
    averaged.  Before its first observation a cell gets the mean of the others.
    """
    valid = ~np.isnan(sm)
    sums = np.zeros((n_days, *sm.shape[1:]))
    counts = np.zeros_like(sums)
    np.add.at(sums, index, np.where(valid, sm, 0.0))
    np.add.at(counts, index, valid)
    day = np.arange(n_days)[:, None, None]
    last = np.maximum.accumulate(np.where(counts > 0, day, -1), axis=0)
    daily = sums / np.maximum(counts, 1)
    out = np.take_along_axis(daily, np.maximum(last, 0), axis=0)
    out = np.where(last >= 0, out, np.nan)
    start = np.isnan(out)
    if start.any():
        mean = np.nanmean(out.reshape(n_days, -1), axis=1)
        out = np.where(start, mean[:, None, None], out)
    return out.astype("float32"), np.where(last >= 0, day - last, -1)


# ---------------------------------------------------------------------------
# 4. River discharge (gauge positions and daily discharge)
# ---------------------------------------------------------------------------
def load_discharge_stations() -> pd.DataFrame:
    """Return one row per gauging station with its coordinates."""
    cache = CACHE_DIR / "discharge_stations.csv"
    if cache.exists():
        df = pd.read_csv(cache)
        print(f"[DISCHARGE] {len(df)} gauges (cached)")
        return df

    rows = []
    for path in sorted(DISCHARGE_DIR.glob("*.nc")):
        try:
            with xr.open_dataset(path) as ds:
                lat = float(np.asarray(ds["gauge_lat"].values).ravel()[0])
                lon = float(np.asarray(ds["gauge_lon"].values).ravel()[0])
                name = str(np.asarray(ds["gauge_name"].values).ravel()[0])
                q = ds["Q"].values.astype("float32")
                times = ds["time"].values
            df = pd.DataFrame({"date": pd.DatetimeIndex(times), "Q": q})
            df["gauge"] = path.stem.replace("EO4FLOOD_braa_", "")
            df["gauge_name"] = name
            df["lat"] = lat
            df["lon"] = lon
            rows.append(df)
        except Exception as exc:  # pragma: no cover
            print(f"  [SKIP] {path.name}: {exc}")
    if not rows:
        return pd.DataFrame(columns=["gauge", "gauge_name", "lat", "lon"])

    allq = pd.concat(rows, ignore_index=True)
    allq.to_csv(CACHE_DIR / "discharge_daily.csv", index=False)
    stations = (allq.groupby(["gauge", "gauge_name", "lat", "lon"], as_index=False)
                .agg(n_days=("Q", "count")))
    stations.to_csv(cache, index=False)
    print(f"[DISCHARGE] {len(stations)} gauges | "
          f"{allq['date'].min():%Y-%m-%d} -> {allq['date'].max():%Y-%m-%d}")
    return stations


# ---------------------------------------------------------------------------
# 5. Analysis grid and the river-network covariate
# ---------------------------------------------------------------------------
def build_analysis_grid(lat_src: np.ndarray, lon_src: np.ndarray):
    """Regular analysis grid covering the CHIRPS domain."""
    lat0 = float(np.floor(lat_src.min() / ANALYSIS_RES) * ANALYSIS_RES)
    lat1 = float(np.ceil(lat_src.max() / ANALYSIS_RES) * ANALYSIS_RES)
    lon0 = float(np.floor(lon_src.min() / ANALYSIS_RES) * ANALYSIS_RES)
    lon1 = float(np.ceil(lon_src.max() / ANALYSIS_RES) * ANALYSIS_RES)
    lat_vec = np.arange(lat0 + ANALYSIS_RES / 2, lat1, ANALYSIS_RES)
    lon_vec = np.arange(lon0 + ANALYSIS_RES / 2, lon1, ANALYSIS_RES)
    print(f"[GRID] {len(lat_vec)} x {len(lon_vec)} cells @ {ANALYSIS_RES} deg "
          f"({len(lat_vec) * len(lon_vec):,} cells)")
    return lat_vec, lon_vec


def river_network_points(wse: pd.DataFrame, discharge: pd.DataFrame) -> np.ndarray:
    """River-network points used for the distance-to-river covariate.

    Altimetry stations and discharge gauges, which sit on a water body, and the
    normal open water of the VIIRS maps of the training flood.
    """
    pts = []
    for frame, lon_col, lat_col in ((wse, "lon", "lat"), (discharge, "lon", "lat")):
        if frame is None or len(frame) == 0:
            continue
        sub = frame.dropna(subset=[lon_col, lat_col])
        if len(sub):
            pts.append(sub[[lon_col, lat_col]].drop_duplicates().to_numpy())
    if pts:
        points = np.vstack(pts)
    else:  # pragma: no cover
        points = np.zeros((0, 2))

    channel = CHANNEL_CACHE.get("points")
    if channel is not None and len(channel):
        points = np.vstack([points, channel])
    print(f"[RIVER] {len(points)} river-network points")
    return points


CHANNEL_CACHE: dict = {}


class RiverMap:
    """Normal open water according to a set of VIIRS maps.

    A grid of 1/1200 degree (VIIRS pixels are four times as wide) over the area
    of the maps.  A pixel is river if at least half of its clear observations
    are normal water, and unknown if it was never seen clearly.
    """

    PER_DEG = 1200

    def __init__(self, paths, read=None):
        read = read or read_axes
        water = seen = None
        for path in paths:
            arr, lat, lon = read(path)
            if water is None:
                j = np.floor(np.array([lat.min(), lat.max()]) * self.PER_DEG).astype(int)
                i = np.floor(np.array([lon.min(), lon.max()]) * self.PER_DEG).astype(int)
                self.j0, self.i0 = j[0], i[0]
                self.shape = (j[1] - j[0] + 1, i[1] - i[0] + 1)
                water, seen = np.zeros(self.shape, "uint16"), np.zeros(self.shape, "uint16")
            rows = _nearest(lat, (self.j0 + np.arange(self.shape[0]) + 0.5) / self.PER_DEG)
            cols = _nearest(lon, (self.i0 + np.arange(self.shape[1]) + 0.5) / self.PER_DEG)
            here = np.full(self.shape, NOT_OBSERVED, "uint8")
            ok_r, ok_c = rows >= 0, cols >= 0
            here[np.ix_(ok_r, ok_c)] = arr[rows[ok_r]][:, cols[ok_c]]
            water += here == NORMAL_WATER
            seen += np.isin(here, (NORMAL_WATER, *FLOOD_CLASSES["VIIRS"]["flood"],
                                   *FLOOD_CLASSES["VIIRS"]["dry"]))
        self.known = seen > 0
        self.river = self.known & (2 * water >= seen)

    def land(self, lat, lon):
        """True for the pixels of a raster that are known not to be river."""
        j = np.floor(lat * self.PER_DEG).astype(int) - self.j0
        i = np.floor(lon * self.PER_DEG).astype(int) - self.i0
        ok_j, ok_i = (j >= 0) & (j < self.shape[0]), (i >= 0) & (i < self.shape[1])
        out = np.zeros((len(lat), len(lon)), bool)
        out[np.ix_(ok_j, ok_i)] = (self.known & ~self.river)[j[ok_j]][:, i[ok_i]]
        return out

    def points(self):
        """(lon, lat) of every river pixel."""
        j, i = np.nonzero(self.river)
        return np.column_stack([(self.i0 + i + 0.5) / self.PER_DEG,
                                (self.j0 + j + 0.5) / self.PER_DEG])


def _nearest(axis, targets):
    """Index of the pixel of a regular axis that holds each target, else -1."""
    k = np.round((targets - axis[0]) / (axis[1] - axis[0])).astype(int)
    return np.where((k >= 0) & (k < len(axis)), k, -1)


def read_axes(path):
    """(values, latitude of the rows, longitude of the columns)."""
    arr, prof = read_raster(path)
    lon, lat = prof.lonlat_grid()
    return arr, lat[:, 0], lon[0]


def viirs_paths(year=None):
    return [p for p in sorted((FLOOD_DIR / "From VIIRS").rglob("*.tif"))
            if year is None or _event_date(p.name).year == year]


def distance_to_river_km(lat_vec: np.ndarray, lon_vec: np.ndarray,
                          points: np.ndarray) -> np.ndarray:
    """Great-circle distance (km) from every analysis cell to the river network."""
    lat_mesh, lon_mesh = np.meshgrid(lat_vec, lon_vec, indexing="ij")
    if len(points) == 0:  # pragma: no cover
        out = np.full(lat_mesh.shape, 50.0, dtype="float32")
    else:
        from scipy.spatial import cKDTree
        lat0 = float(lat_vec.mean())
        kx = 111.32 * np.cos(np.radians(lat0))
        ky = 110.57
        tree = cKDTree(points * np.array([kx, ky]))
        px = lon_mesh.ravel() * kx
        py = lat_mesh.ravel() * ky
        dist, _ = tree.query(np.column_stack([px, py]), k=1)
        out = dist.reshape(lat_mesh.shape).astype("float32")
    print(f"[RIVER] distance-to-river grid {out.shape} "
          f"(min {out.min():.2f} km, median {np.median(out):.2f} km)")
    return out


# ---------------------------------------------------------------------------
# 6. Flood extent -> analysis grid
# ---------------------------------------------------------------------------
def _classify_source(name: str) -> str:
    upper = name.upper()
    if "S1" in upper:
        return "S1"
    if "S2" in upper:
        return "S2"
    if "VIIRS" in upper:
        return "VIIRS"
    return "UNKNOWN"


def _event_date(name: str):
    dates = re.findall(r"\d{8}", name)
    for d in dates:
        try:
            return datetime.strptime(d, "%Y%m%d").date()
        except ValueError:
            continue
    return None


def list_flood_events() -> pd.DataFrame:
    """Inventory of all EO4FLOOD flood-extent rasters with their event date."""
    rows = []
    for path in sorted(FLOOD_DIR.rglob("*.tif")):
        source = _classify_source(path.name)
        date = _event_date(path.name)
        if source not in FLOOD_CLASSES or date is None:
            continue
        rows.append({"path": path, "source": source, "date": date,
                     "name": path.name})
    df = pd.DataFrame(rows).sort_values(["date", "source"]).reset_index(drop=True)
    print(f"[FLOOD] {len(df)} flood rasters | {df['date'].min()} -> {df['date'].max()}")
    return df


def aggregate_raster_to_grid(path: Path, source: str, lat_vec: np.ndarray,
                              lon_vec: np.ndarray, river_map: RiverMap | None = None):
    """Aggregate one flood-extent raster onto the analysis grid.

    Returns (flooded_count, valid_count, expected_count) integer arrays with
    the shape of the analysis grid.  With a ``river_map``, Sentinel pixels on
    normal water, or where it is unknown, count as not observed.
    """
    arr, prof = read_raster(path)
    if river_map is not None and source != "VIIRS":
        lon, lat = prof.lonlat_grid()
        arr = np.where(river_map.land(lat[:, 0], lon[0]), arr, NOT_OBSERVED)
    rules = FLOOD_CLASSES[source]
    flood_vals = np.array(sorted(rules["flood"]))
    dry_vals = np.array(sorted(rules["dry"]))

    valid = np.isin(arr, np.concatenate([flood_vals, dry_vals]))
    flood = np.isin(arr, flood_vals)

    lon, lat = prof.lonlat_grid()
    jj, ii = np.nonzero(valid)
    cell_j = np.floor((lat[jj, ii] - lat_vec[0]) / ANALYSIS_RES + 0.5).astype("int64")
    cell_i = np.floor((lon[jj, ii] - lon_vec[0]) / ANALYSIS_RES + 0.5).astype("int64")
    inside = (cell_j >= 0) & (cell_j < len(lat_vec)) & (cell_i >= 0) & (cell_i < len(lon_vec))
    cell_j, cell_i = cell_j[inside], cell_i[inside]
    valid_pix = valid[jj, ii][inside]
    flood_pix = flood[jj, ii][inside]

    n_cells = len(lat_vec) * len(lon_vec)
    valid_count = np.bincount(cell_j * len(lon_vec) + cell_i, minlength=n_cells)
    flood_count = np.bincount(cell_j * len(lon_vec) + cell_i,
                              weights=flood_pix.astype("float64"),
                              minlength=n_cells)

    # expected number of pixels per cell given the raster resolution
    res_deg = prof.resolution[0]
    pix_per_cell = (ANALYSIS_RES / res_deg) ** 2
    expected = np.full(n_cells, pix_per_cell)
    return (flood_count.reshape(len(lat_vec), len(lon_vec)),
            valid_count.reshape(len(lat_vec), len(lon_vec)),
            expected.reshape(len(lat_vec), len(lon_vec)))


# ---------------------------------------------------------------------------
# 7. Feature assembly
# ---------------------------------------------------------------------------
def bilinear_upsample(field: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
                      dst_lat: np.ndarray, dst_lon: np.ndarray) -> np.ndarray:
    """Bilinear resampling of a 2-D field onto the target coordinate vectors."""
    lat_mesh, lon_mesh = np.meshgrid(dst_lat, dst_lon, indexing="ij")

    def _weights(src, dst):
        idx = np.searchsorted(src, dst) - 1
        idx = np.clip(idx, 0, len(src) - 2)
        lo, hi = src[idx], src[idx + 1]
        w = (dst - lo) / np.where(hi - lo == 0, 1e-12, hi - lo)
        return idx, np.clip(w, 0.0, 1.0)

    j0, wj = _weights(src_lat, lat_mesh.ravel())
    i0, wi = _weights(src_lon, lon_mesh.ravel())
    j1, i1 = j0 + 1, i0 + 1
    f = field[j0, i0] * (1 - wj) * (1 - wi) + field[j0, i1] * (1 - wj) * wi \
        + field[j1, i0] * wj * (1 - wi) + field[j1, i1] * wj * wi
    return f.reshape(lat_mesh.shape)


def nearest_upsample(field: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
                     dst_lat: np.ndarray, dst_lon: np.ndarray) -> np.ndarray:
    """Nearest-neighbour resampling of a 2-D field."""
    lat_mesh, lon_mesh = np.meshgrid(dst_lat, dst_lon, indexing="ij")

    def _index(src, dst):
        idx = np.searchsorted(src, dst)
        idx = np.clip(idx, 0, len(src) - 1)
        left = np.clip(idx - 1, 0, len(src) - 1)
        pick = np.where(np.abs(dst - src[left]) <= np.abs(dst - src[idx]), left, idx)
        return pick

    j = _index(src_lat, lat_mesh.ravel())
    i = _index(src_lon, lon_mesh.ravel())
    return field[j, i].reshape(lat_mesh.shape)


def build_date_features(event_date, precip_ds, precip_lat, precip_lon, precip_dates,
                         smap_dates, smap_values, smap_lat, smap_lon,
                         dist2river, lat_vec, lon_vec):
    """Assemble the antecedent fields for one event date.

    Returns a dict with
        temporal : (SEQ_LEN, 3) x grid   - rainfall, 3-day mean rainfall, soil moisture
        patch    : (3, PATCH, PATCH) x grid-ready 2-D fields
    """
    window = [event_date - timedelta(days=k) for k in range(SEQ_LEN - 1, -1, -1)]
    day_idx = []
    for d in window:
        pos = precip_dates.searchsorted(pd.Timestamp(d))
        if pos >= len(precip_dates) or precip_dates[pos].date() != d:
            raise KeyError(f"no CHIRPS record for {d}")
        day_idx.append(pos)

    precip_src = precipitation_series(precip_ds, precip_dates, day_idx)  # (SEQ, lat, lon)
    precip = np.stack([bilinear_upsample(precip_src[t], precip_lat, precip_lon,
                                         lat_vec, lon_vec) for t in range(SEQ_LEN)])

    sm = []
    for d in window:
        pos = smap_dates.searchsorted(pd.Timestamp(d))
        if pos >= len(smap_dates) or smap_dates[pos].date() != d:
            raise KeyError(f"no SMAP record for {d}")
        sm.append(nearest_upsample(smap_values[pos], smap_lat, smap_lon, lat_vec, lon_vec))
    soil = np.stack(sm)

    rain3 = np.zeros_like(precip)
    for t in range(SEQ_LEN):
        lo = max(0, t - 2)
        rain3[t] = precip[lo:t + 1].mean(axis=0)

    temporal_fields = {
        "rain_1d": precip,
        "rain_3d": rain3,
        "soil_moisture": soil,
    }
    patch_fields = {
        "rain_7d": precip.sum(axis=0),
        "soil_moisture": soil[-1],
        "dist_to_river": np.log1p(dist2river),
    }
    return temporal_fields, patch_fields


def extract_patches(field: np.ndarray, js: np.ndarray, is_: np.ndarray,
                    patch: int = PATCH) -> np.ndarray:
    """Extract (N, patch, patch) neighbourhoods centred on the given cells."""
    n = len(js)
    out = np.empty((n, patch, patch), dtype="float32")
    half = patch // 2
    nj, ni = field.shape
    for k in range(n):
        j, i = js[k], is_[k]
        j0, j1 = max(0, j - half), min(nj, j + half + 1)
        i0, i1 = max(0, i - half), min(ni, i + half + 1)
        block = field[j0:j1, i0:i1]
        out[k, :j1 - j0, :i1 - i0] = block
        if j - half < 0:
            out[k, j0 - j + half:, :] = block[0, :]
        if i - half < 0:
            out[k, :, i0 - i + half:] = block[:, 0:1]
        if j + half + 1 > nj:
            out[k, :j + half + 1 - nj, :] = block[-1:, :]
        if i + half + 1 > ni:
            out[k, :, :i + half + 1 - ni] = block[:, -1:]
    return out


# ---------------------------------------------------------------------------
# 8. Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 74)
    print("Brahmaputra flood dataset construction (leakage-free)")
    print("=" * 74)

    print("\n[1/8] altimetry stations")
    wse = load_wse_table()
    wse.to_csv(CACHE_DIR / "wse_observations.csv", index=False)

    print("\n[2/8] discharge gauges")
    discharge = load_discharge_stations()

    print("\n[3/8] precipitation and soil moisture")
    precip_ds, precip_lat, precip_lon, precip_dates = load_precip_source()
    smap_dates, smap_values, smap_lat, smap_lon = load_soil_moisture_daily()

    print("\n[4/8] analysis grid and river network")
    lat_vec, lon_vec = build_analysis_grid(precip_lat, precip_lon)
    # the river behind the distance input comes from the training flood alone;
    # both floods are used to take river pixels out of the Sentinel labels
    CHANNEL_CACHE["points"] = RiverMap(viirs_paths(2020)).points()
    river_map = RiverMap(viirs_paths())
    river_points = river_network_points(wse, discharge)
    dist2river = distance_to_river_km(lat_vec, lon_vec, river_points)

    print("\n[5/8] flood extent inventory")
    events = list_flood_events()

    print("\n[6/8] aggregating flood rasters onto the analysis grid")
    event_rows = []
    labels_by_event = {}
    for _, ev in events.iterrows():
        flood_count, valid_count, expected = aggregate_raster_to_grid(
            ev["path"], ev["source"], lat_vec, lon_vec, river_map)
        valid_frac = valid_count / np.maximum(expected, 1)
        flood_frac = flood_count / np.maximum(valid_count, 1)
        is_flood = (flood_frac >= FLOOD_FRACTION_THRESHOLD) & (valid_frac >= MIN_VALID_FRACTION)
        is_dry = (flood_count == 0) & (valid_frac >= MIN_VALID_FRACTION)
        labels_by_event[(ev["date"], ev["source"], ev["name"])] = (is_flood, is_dry,
                                                                   valid_frac, flood_frac)
        event_rows.append({
            "date": ev["date"], "source": ev["source"], "file": ev["name"],
            "cells_observed": int((valid_frac >= MIN_VALID_FRACTION).sum()),
            "cells_flooded": int(is_flood.sum()),
            "cells_dry": int(is_dry.sum()),
            "mean_valid_fraction": float(valid_frac[valid_frac > 0].mean())
            if (valid_frac > 0).any() else 0.0,
            "mean_flood_fraction": float(flood_frac[valid_frac >= MIN_VALID_FRACTION].mean())
            if (valid_frac >= MIN_VALID_FRACTION).any() else 0.0,
            "basin_flood_fraction": float(flood_count.sum() / max(valid_count.sum(), 1)),
        })
        print(f"    {ev['date']} {ev['source']:>5s} | observed {int((valid_frac >= MIN_VALID_FRACTION).sum()):>6d} "
              f"| flooded {int(is_flood.sum()):>5d} | dry {int(is_dry.sum()):>6d} "
              f"| flood area {100 * flood_count.sum() / max(valid_count.sum(), 1):5.2f}%")

    event_df = pd.DataFrame(event_rows)
    event_df.to_csv(OUT_DIR / "events.csv", index=False)

    # ---- quality filtering ---------------------------------------------
    # An event is usable when the cell is observed over a large part of the
    # raster, when both classes are present and when the flooded area is a
    # meaningful fraction of the observed area.
    event_df["usable"] = (
        (event_df["cells_flooded"] >= 20)
        & (event_df["cells_dry"] >= 20)
        & (event_df["basin_flood_fraction"] >= 0.005)
        # the external set must not contain the training flood
        & ~((event_df["source"] == "S2") & (pd.to_datetime(event_df["date"]).dt.year <= 2020))
    )
    # Sentinel-2 is kept aside as a second sensor for testing.  Its water class
    # includes the river, so only the area of the river map can be used.
    event_df["group"] = np.where(event_df["source"] == "S2", "external", "train_pool")
    dropped = event_df[~event_df["usable"]]
    if len(dropped):
        print(f"\n    [QUALITY] {len(dropped)} raster(s) dropped (insufficient observation, "
              f"degenerate class balance, or Sentinel-2 of the training flood):")
        for _, r in dropped.iterrows():
            print(f"       {r['date']} {r['source']:>5s} flooded={r['cells_flooded']:>5d} "
                  f"dry={r['cells_dry']:>6d} flood_area={100 * r['basin_flood_fraction']:.2f}%")
    print(f"\n    [QUALITY] {int(event_df['usable'].sum())} of {len(event_df)} rasters retained "
          f"({int(((event_df['usable']) & (event_df['group'] == 'train_pool')).sum())} training, "
          f"{int(((event_df['usable']) & (event_df['group'] == 'external')).sum())} external)")
    good = event_df[event_df["usable"]].copy()

    print("\n[7/8] assembling samples")
    spatial_all, temporal_all, labels_all = [], [], []
    meta_rows, soil_age = [], []
    for _, ev in good.iterrows():
        is_flood, is_dry, _, _ = labels_by_event[
            (ev["date"], ev["source"], ev["file"])]
        js, is_ = np.nonzero(is_flood | is_dry)
        if len(js) == 0:
            continue
        y = is_flood[js, is_].astype("float32")

        temporal_fields, patch_fields = build_date_features(
            ev["date"], precip_ds, precip_lat, precip_lon, precip_dates,
            smap_dates, smap_values, smap_lat, smap_lon, dist2river, lat_vec, lon_vec)

        temporal = np.stack([
            temporal_fields["rain_1d"][:, js, is_].T,
            temporal_fields["rain_3d"][:, js, is_].T,
            temporal_fields["soil_moisture"][:, js, is_].T,
        ], axis=2).astype("float32")           # (N, SEQ, 3)

        spatial = np.stack([
            extract_patches(patch_fields["rain_7d"], js, is_),
            extract_patches(patch_fields["soil_moisture"], js, is_),
            extract_patches(patch_fields["dist_to_river"], js, is_),
        ], axis=1).astype("float32")           # (N, 3, PATCH, PATCH)

        day = smap_dates.get_loc(pd.Timestamp(ev["date"]))
        age = np.stack([nearest_upsample(load_soil_moisture_daily.age[k], smap_lat, smap_lon,
                                         lat_vec, lon_vec)[js, is_]
                        for k in range(day - SEQ_LEN + 1, day + 1)])
        soil_age.append(age.ravel())
        spatial_all.append(spatial)
        temporal_all.append(temporal)
        labels_all.append(y)
        for k in range(len(js)):
            meta_rows.append({
                "date": ev["date"], "source": ev["source"], "group": ev["group"],
                "cell_j": int(js[k]), "cell_i": int(is_[k]),
                "lon": float(lon_vec[is_[k]]), "lat": float(lat_vec[js[k]]),
                "label": int(y[k]),
            })
        print(f"    {ev['date']} {ev['source']:>5s} [{ev['group']:>8s}] -> {len(js):>6d} samples "
              f"({int(y.sum())} flooded / {int((1 - y).sum())} dry)")

    spatial = np.concatenate(spatial_all)
    temporal = np.concatenate(temporal_all)
    labels = np.concatenate(labels_all)
    meta = pd.DataFrame(meta_rows)

    # safety net: no non-finite value may reach the model
    for name, arr in (("spatial", spatial), ("temporal", temporal)):
        bad = int((~np.isfinite(arr)).sum())
        if bad:
            print(f"    [WARN] {bad} non-finite values in {name} replaced by 0")
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if name == "spatial":
            spatial = arr
        else:
            temporal = arr

    print("\n[8/8] splits, normalisation and export")
    # chronological split: 2020 events train, 2024 events test
    meta["year"] = pd.to_datetime(meta["date"]).dt.year
    pool = meta["group"] == "train_pool"
    train_mask = pool & (meta["year"] <= 2020)
    test_mask = pool & (meta["year"] >= 2024)
    external_mask = meta["group"] == "external"

    # two 2020 events are held out for validation / early stopping
    train_dates = sorted(meta.loc[train_mask, "date"].unique())
    val_dates = train_dates[-2:] if len(train_dates) >= 4 else []
    val_mask = train_mask & meta["date"].isin(val_dates)
    train_mask = train_mask & ~meta["date"].isin(val_dates)

    tr_spatial = spatial[train_mask.to_numpy()]
    tr_temporal = temporal[train_mask.to_numpy()]
    means_s = tr_spatial.transpose(1, 0, 2, 3).reshape(tr_spatial.shape[1], -1).mean(axis=1)
    stds_s = tr_spatial.transpose(1, 0, 2, 3).reshape(tr_spatial.shape[1], -1).std(axis=1)
    stds_s[stds_s == 0] = 1.0
    means_t = tr_temporal.transpose(2, 0, 1).reshape(tr_temporal.shape[2], -1).mean(axis=1)
    stds_t = tr_temporal.transpose(2, 0, 1).reshape(tr_temporal.shape[2], -1).std(axis=1)
    stds_t[stds_t == 0] = 1.0

    spatial_n = ((spatial - means_s.reshape(1, -1, 1, 1)) / stds_s.reshape(1, -1, 1, 1)).astype("float32")
    temporal_n = ((temporal - means_t.reshape(1, 1, -1)) / stds_t.reshape(1, 1, -1)).astype("float32")

    stats = {
        "spatial_channels": ["rain_7d_accumulation", "soil_moisture", "log_dist_to_river"],
        "temporal_features": ["rain_1d", "rain_3d_mean", "soil_moisture"],
        "spatial_means": means_s.tolist(),
        "spatial_stds": stds_s.tolist(),
        "temporal_means": means_t.tolist(),
        "temporal_stds": stds_t.tolist(),
        "analysis_resolution_deg": ANALYSIS_RES,
        "sequence_length": SEQ_LEN,
        "patch_size": PATCH,
    }
    (OUT_DIR / "normalization_stats.json").write_text(json.dumps(stats, indent=2))

    np.savez_compressed(
        OUT_DIR / "dataset.npz",
        spatial=spatial_n, temporal=temporal_n, labels=labels,
        spatial_raw=spatial.astype("float32"), temporal_raw=temporal.astype("float32"),
        train_mask=train_mask.to_numpy(), val_mask=val_mask.to_numpy(),
        test_mask=test_mask.to_numpy(), external_mask=external_mask.to_numpy(),
        lat_vec=lat_vec, lon_vec=lon_vec,
    )
    meta.to_csv(OUT_DIR / "samples.csv", index=False)

    quality = {
        "n_samples": int(len(labels)),
        "n_flood": int(labels.sum()),
        "n_dry": int(len(labels) - labels.sum()),
        "flood_fraction": float(labels.mean()),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "n_external": int(external_mask.sum()),
        "train_flood_fraction": float(labels[train_mask.to_numpy()].mean()),
        "val_flood_fraction": float(labels[val_mask.to_numpy()].mean())
        if val_mask.sum() else None,
        "test_flood_fraction": float(labels[test_mask.to_numpy()].mean()),
        "external_flood_fraction": float(labels[external_mask.to_numpy()].mean())
        if external_mask.sum() else None,
        "train_dates": [str(d) for d in sorted(meta.loc[train_mask, "date"].unique().tolist())],
        "val_dates": [str(d) for d in sorted(meta.loc[val_mask, "date"].unique().tolist())],
        "test_dates": [str(d) for d in sorted(meta.loc[test_mask, "date"].unique().tolist())],
        "external_dates": [str(d) for d in sorted(meta.loc[external_mask, "date"].unique().tolist())],
        "n_events_retained": int(len(good)),
        "n_events_dropped": int(len(dropped)),
        "soil_moisture_age_days": {
            "share_same_day": float((np.concatenate(soil_age) == 0).mean()),
            "mean": float(np.concatenate(soil_age).mean()),
            "max": int(np.concatenate(soil_age).max())},
        "leakage_controls": [
            "flood observations are never used as model input",
            "z-score statistics fitted on the training split only",
            "chronological event split (train 2020 / test 2024)",
            "Sentinel-2 rasters (different class convention, wider footprint) "
            "kept out of training as an independent external validation set",
        ],
    }
    (OUT_DIR / "data_quality.json").write_text(json.dumps(quality, indent=2))

    print("\n" + "=" * 74)
    print(f"samples        : {quality['n_samples']:,} "
          f"({quality['n_flood']:,} flooded / {quality['n_dry']:,} dry)")
    print(f"train / val / test / external : {quality['n_train']:,} / {quality['n_val']:,} / "
          f"{quality['n_test']:,} / {quality['n_external']:,}")
    print(f"test flood fraction      : {quality['test_flood_fraction']:.3f}")
    print(f"external flood fraction  : {quality['external_flood_fraction']:.3f}")
    print(f"outputs          : {OUT_DIR}")
    print("=" * 74)


if __name__ == "__main__":
    main()
