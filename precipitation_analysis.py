"""precipitation_analysis.py

Analyse Brahmaputra basin precipitation from NetCDF and produce a readable
time-series graph.

Inputs (read-only, never modified):
    Precipitation/EO4FLOOD_Precipitation_CHIRPS_braa.nc   (preferred: mm/day)

If the CHIRPS file is missing, the script explains which file is required
rather than generating fake data.

Outputs (written to clean_graphs/):
    precipitation_analysis.csv   -> basin-average precipitation time series
    precipitation_graph.png      -> readable time-series plot
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PRECIP_DIR = BASE_DIR / "Precipitation"
OUT_DIR = BASE_DIR / "clean_graphs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# The supplied CHIRPS file contains fixed-point values in thousandths of a
# millimetre despite missing scale-factor metadata. Applying this conversion
# restores the documented mm/day scale before averaging.
CHIRPS_VALUE_SCALE = 0.001

# Preference order: daily products first (mm/day is directly interpretable).
PREFERRED_FILES = [
    "EO4FLOOD_Precipitation_CHIRPS_braa.nc",      # mm/day (daily)
    "EO4FLOOD_Precipitation_GSMAP_Gauge_braa.nc", # mm/day-ish
    "EO4FLOOD_Precipitation_GSMAP_MVK_braa.nc",
    "EO4FLOOD_Precipitation_GSMAP_NRT_braa.nc",
    "EO4FLOOD_Precipitation_IMERG_ER_braa.nc",    # mm/hour (hourly)
    "EO4FLOOD_Precipitation_IMERG_FR_braa.nc",
    "EO4FLOOD_Precipitation_IMERG_LR_braa.nc",
    "EO4FLOOD_Precipitation_ERA5_braa.nc",        # mm/hour (hourly)
    "EO4FLOOD_Precipitation_SM2RAIN_ASCAT_braa.nc",
]

TIME_UNITS_ATTR = "units"   # e.g. "hours since 2000-01-01 0:0:0"


def _decode_time(hours_since, units_str):
    """Convert 'hours since <epoch>' numeric time to pandas DatetimeIndex."""
    # Extract epoch datetime from a string like "hours since 2000-01-01 0:0:0".
    if "since" not in units_str:
        raise ValueError(f"Unsupported time units: {units_str!r}")
    epoch_str = units_str.split("since", 1)[1].strip()
    epoch = pd.Timestamp(epoch_str)
    return epoch + pd.to_timedelta(hours_since, unit="h")


def load_precipitation():
    """Find and load the best available precipitation NetCDF file.

    Returns (ds, filename) or (None, None) if no suitable file exists.
    """
    for fname in PREFERRED_FILES:
        fpath = PRECIP_DIR / fname
        if not fpath.exists():
            continue
        try:
            ds = xr.open_dataset(fpath, decode_times=False)
            # Validate required structure.
            if "Precipitation" not in ds.data_vars:
                ds.close()
                print(f"[SKIP] {fname}: no 'Precipitation' data variable.")
                continue
            if "time" not in ds.dims:
                ds.close()
                print(f"[SKIP] {fname}: no time dimension.")
                continue
            print(f"[LOAD] {fname}")
            return ds, fname
        except Exception as exc:
            print(f"[ERROR] Could not open {fname}: {exc}")
            continue
    return None, None


def compute_basin_average(ds, fname):
    """Compute the spatial (lat-lon) mean precipitation time series.

    CHIRPS / GSMAP / IMERG store precip as a rate (mm/day or mm/hour). We
    take the spatial MEAN over the lat-lon domain so the result remains a
    rate in the same units (we do NOT sum grid cells, which would invent a
    non-physical total).

    Note: in these files the lat/lon arrays may be stored as *data variables*
    rather than coordinates (e.g. CHIRPS has dims ('time','latitude','longitude')
    with separate 'lat'/'longitude' data variables). We therefore derive the
    spatial dimension names directly from the Precipitation variable.
    """
    precip = ds["Precipitation"]  # dims: (time, latitude, longitude)
    scale = CHIRPS_VALUE_SCALE if "CHIRPS" in fname else 1.0

    # Spatial dimensions = all dims except 'time'.
    spatial_dims = [d for d in precip.dims if d != "time"]
    if len(spatial_dims) != 2:
        raise ValueError(
            f"Expected Precipitation dims (time, lat, lon), got {precip.dims}"
        )

    # Spatial mean over latitude & longitude, skipping NaN.
    spatial_mean = (precip * scale).mean(dim=spatial_dims, skipna=True)

    # Decode time.
    time_vals = ds["time"].values
    units = ds["time"].attrs.get(TIME_UNITS_ATTR, "")
    times = _decode_time(time_vals, units)

    out = pd.DataFrame({
        "time": times,
        "precipitation": spatial_mean.values.astype("float64"),
    })
    out = out.dropna(subset=["precipitation"]).sort_values("time").reset_index(drop=True)
    return out, spatial_dims[0], spatial_dims[1], scale


def plot_precipitation(df, fname, lat_name, lon_name):
    """Plot the basin-average precipitation time series."""
    # Determine units label from file name.
    if "CHIRPS" in fname or "GSMAP" in fname:
        unit_label = "mm/day"
    elif "IMERG" in fname or "ERA5" in fname:
        unit_label = "mm/hour"
    else:
        unit_label = "mm"

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df["time"], df["precipitation"], color="steelblue", lw=0.8, alpha=0.9)
    ax.set_title(f"Brahmaputra Basin Average Precipitation ({fname})")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Average precipitation ({unit_label})")
    ax.grid(True, ls="--", alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(OUT_DIR / "precipitation_graph.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Brahmaputra precipitation analysis")
    print(f"Precipitation directory: {PRECIP_DIR}\n")

    ds, fname = load_precipitation()
    if ds is None:
        print("\nRESULT: No suitable precipitation NetCDF file found.")
        print(f"Expected one of: {', '.join(PREFERRED_FILES)}")
        print(f"In: {PRECIP_DIR}")
        print("No precipitation graph or CSV will be generated (no fake data created).")
        return

    try:
        df, lat_name, lon_name, scale = compute_basin_average(ds, fname)

        if df.empty:
            print("ERROR: No valid precipitation time series after spatial averaging.")
            return

        # Save CSV.
        csv_path = OUT_DIR / "precipitation_analysis.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path}  ({len(df)} time steps)")
        print(f"Time range : {df['time'].min()} -> {df['time'].max()}")
        print(f"Precip range: {df['precipitation'].min():.3f} -> {df['precipitation'].max():.3f}")
        if scale != 1:
            print(f"Applied source-value scale factor: {scale:g}")

        # Plot.
        plot_precipitation(df, fname, lat_name, lon_name)
        print(f"Saved: {OUT_DIR / 'precipitation_graph.png'}")
        print("\nDone.")

    finally:
        ds.close()


if __name__ == "__main__":
    main()
