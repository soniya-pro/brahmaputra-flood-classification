"""clean_water_level.py

Load Brahmaputra water surface elevation (WSE) data from the per-station
NetCDF files, validate and clean it, and export a tidy CSV plus summary
graphs.

Inputs (read-only, never modified):
    water_level/water_level_at_VS/EO4FLOOD_<station>_water_level_altimetry.nc

Outputs (written to clean_graphs/):
    water_level_cleaned.csv      -> one row per valid satellite observation
    station_summary.csv          -> per-station count / median / min / max
    brahmaputra_water_level_combined.png -> combined scatter of all stations
    anomaly_combined.png         -> anomaly relative to each station's median
    seasonal_cycle.png           -> mean anomaly by calendar month
    stations/<station>.png       -> per-station time series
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
WLSRC_DIR = BASE_DIR / "water_level" / "water_level_at_VS"
OUT_DIR = BASE_DIR / "clean_graphs"
STATION_DIR = OUT_DIR / "stations"

OUT_DIR.mkdir(parents=True, exist_ok=True)
STATION_DIR.mkdir(parents=True, exist_ok=True)

# Variables expected inside each water-level NetCDF file.
TIME_VAR = "datetime"   # string, UTC "YYYY-MM-DD HH:MM:SS"
WSE_VAR = "wse"         # water surface elevation, unit: m
WSE_U_VAR = "wse_u"     # uncertainty, unit: m


def extract_station_id(nc_path: Path) -> str:
    """Extract the numeric station id from a filename like
    EO4FLOOD_10509_water_level_altimetry.nc -> '10509'."""
    name = nc_path.name
    # Expected pattern: EO4FLOOD_<station>_water_level_altimetry.nc
    parts = name.split("_")
    if len(parts) >= 2:
        return parts[1]
    # Fallback: return the filename stem without extension.
    return nc_path.stem


def load_one_file(nc_path: Path) -> pd.DataFrame | None:
    """Load a single water-level NetCDF file into a tidy DataFrame.

    Returns None if the file cannot be read or contains no usable rows.
    """
    station_id = extract_station_id(nc_path)
    try:
        with xr.open_dataset(nc_path, decode_times=False) as ds:
            # --- required variables ---------------------------------------
            if TIME_VAR not in ds.data_vars or WSE_VAR not in ds.data_vars:
                print(f"  [SKIP] {nc_path.name}: missing '{TIME_VAR}' or '{WSE_VAR}'")
                return None

            # Read as numpy arrays to avoid keeping the file handle open.
            time_raw = ds[TIME_VAR].values
            wse = ds[WSE_VAR].values.astype("float64")

            # Optional variables.
            wse_u = ds[WSE_U_VAR].values.astype("float64") if WSE_U_VAR in ds.data_vars else None
            mission = ds["mission"].values if "mission" in ds.data_vars else None
            phase = ds["phase"].values if "phase" in ds.data_vars else None
            timeliness = ds["timeliness"].values if "timeliness" in ds.data_vars else None

            n = len(time_raw)

            # --- parse datetimes -----------------------------------------
            # datetime is stored as a fixed-width string array, e.g.
            # "2008-10-11 08:28:15".
            try:
                dates = pd.to_datetime(time_raw, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            except Exception:
                dates = pd.to_datetime(time_raw, errors="coerce")

            # --- build dataframe ------------------------------------------
            df = pd.DataFrame({
                "date": dates,
                "wse": wse,
                "station": station_id,
                "source": nc_path.name,
            })
            if wse_u is not None:
                df["wse_u"] = wse_u
            if mission is not None:
                df["mission"] = mission
            if phase is not None:
                df["phase"] = phase
            if timeliness is not None:
                df["timeliness"] = timeliness

            return df

    except Exception as exc:
        print(f"  [ERROR] {nc_path.name}: {exc}")
        return None


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the combined water-level DataFrame.

    Steps:
      1. Drop rows with unparseable dates.
      2. Drop rows with missing / non-finite WSE.
      3. Drop exact duplicates (same station + same timestamp).
      4. Sort by station then date.
    """
    n0 = len(df)

    # 1. Unparseable dates.
    bad_date = df["date"].isna()
    if bad_date.any():
        print(f"  Dropped {int(bad_date.sum())} rows with unparseable dates.")
        df = df.loc[~bad_date].copy()

    # 2. Missing / non-finite WSE.
    bad_wse = ~df["wse"].notna() | ~np.isfinite(df["wse"])
    if bad_wse.any():
        print(f"  Dropped {int(bad_wse.sum())} rows with missing/non-finite WSE.")
        df = df.loc[~bad_wse].copy()

    # 3. Exact duplicates (station + timestamp).
    dup_keys = ["station", "date"]
    n_dups = df.duplicated(subset=dup_keys, keep=False).sum()
    if n_dups:
        print(f"  Dropped {int(n_dups)} duplicate rows (station + timestamp).")
        df = df.drop_duplicates(subset=dup_keys, keep="first")

    # 4. Sort.
    df = df.sort_values(["station", "date"]).reset_index(drop=True)

    print(f"  Rows: {n0} -> {len(df)} after cleaning.")
    return df


def plot_combined(df: pd.DataFrame):
    """Combined scatter of all valid satellite observations."""
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.scatter(df["date"], df["wse"], s=4, alpha=0.25, linewidths=0,
               color="steelblue", label="All valid satellite observations")
    ax.set_title("Brahmaputra River Water Surface Elevation (Combined)")
    ax.set_xlabel("Year")
    ax.set_ylabel("WSE (m)")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.savefig(OUT_DIR / "brahmaputra_water_level_combined.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_anomaly(df: pd.DataFrame):
    """Anomaly relative to each station's median."""
    df = df.copy()
    df["anomaly"] = df["wse"] - df.groupby("station")["wse"].transform("median")

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.scatter(df["date"], df["anomaly"], s=4, alpha=0.25, linewidths=0,
               color="steelblue", rasterized=True,
               label="Anomaly (observation - station median)")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("Brahmaputra WSE Anomaly (station median subtracted)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Anomaly (m)")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.savefig(OUT_DIR / "anomaly_combined.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return df


def plot_seasonal_cycle(df: pd.DataFrame):
    """Mean anomaly by calendar month."""
    df = df.copy()
    df["month"] = df["date"].dt.month
    season = df.groupby("month")["anomaly"].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(season.index, season.values, color="steelblue", alpha=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean anomaly (m)")
    ax.set_title("Seasonal Cycle of WSE Anomaly")
    ax.grid(axis="y", ls="--", alpha=0.3)
    fig.savefig(OUT_DIR / "seasonal_cycle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_station(df: pd.DataFrame):
    """One time-series PNG per station."""
    for st, g in df.groupby("station"):
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(g["date"], g["wse"], ".", ms=3, alpha=0.6, color="steelblue")
        ax.set_title(f"Station {st}  (median {g['wse'].median():.1f} m, n={len(g)})")
        ax.set_xlabel("Year")
        ax.set_ylabel("WSE (m)")
        ax.grid(True, ls="--", alpha=0.3)
        fig.autofmt_xdate()
        fig.savefig(STATION_DIR / f"{st}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def station_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-station summary statistics, saved to CSV."""
    summary = (
        df.groupby("station")["wse"]
        .agg(count="count", median="median", min="min", max="max")
        .assign(range=lambda d: d["max"] - d["min"])
        .sort_values("median", ascending=False)  # upstream (high) -> downstream (low)
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "station_summary.csv", index=False)
    return summary


def main():
    print("Brahmaputra water-level cleaner")
    print(f"Source directory : {WLSRC_DIR}")
    print(f"Output directory : {OUT_DIR}\n")

    nc_files = sorted(WLSRC_DIR.rglob("*_water_level_altimetry.nc"))
    if not nc_files:
        print(f"ERROR: No water-level NetCDF files found in {WLSRC_DIR}")
        return

    print(f"Found {len(nc_files)} NetCDF file(s). Loading...\n")

    frames = []
    for nc_path in nc_files:
        df = load_one_file(nc_path)
        if df is not None and len(df):
            frames.append(df)

    if not frames:
        print("ERROR: No data could be loaded from any NetCDF file.")
        return

    print(f"\nCombining {len(frames)} station file(s)...")
    data = pd.concat(frames, ignore_index=True)
    print(f"Combined rows before cleaning: {len(data)}")

    print("\nCleaning data...")
    data = clean_dataframe(data)

    if data.empty:
        print("ERROR: No valid rows remain after cleaning.")
        return

    # Export cleaned CSV.
    cleaned_csv = OUT_DIR / "water_level_cleaned.csv"
    data.to_csv(cleaned_csv, index=False)
    print(f"\nSaved cleaned data: {cleaned_csv}  ({len(data)} rows, {len(data['station'].unique())} stations)")
    print(f"Date range : {data['date'].min()} -> {data['date'].max()}")
    print(f"WSE range  : {data['wse'].min():.3f} m -> {data['wse'].max():.3f} m")

    # Station summary.
    summary = station_summary(data)
    print(f"\nSaved station summary: {OUT_DIR / 'station_summary.csv'} ({len(summary)} stations)")
    print("\nTop 10 stations by median WSE (upstream -> downstream):")
    print(summary.head(10).to_string(index=False))

    # Plots.
    print("\nGenerating plots...")
    plot_combined(data)
    data = plot_anomaly(data)          # adds 'anomaly' column
    plot_seasonal_cycle(data)
    plot_per_station(data)

    print(f"\nDone. All outputs are in: {OUT_DIR}")


if __name__ == "__main__":
    main()
