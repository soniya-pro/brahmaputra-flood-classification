"""inspect_nc.py

Inspect all NetCDF (.nc) files in the Brahmaputra project data folders and
report variables, dimensions, coordinates, attributes, units, and missing
values.

This script is READ-ONLY: it never modifies or deletes any source data.

Usage:
    python inspect_nc.py            # summary mode (per-folder counts, clean output)
    python inspect_nc.py --detail   # full per-file inspection (verbose)

Expected folder layout (relative to BASE_DIR):
    water_level/water_level_at_VS/   -> EO4FLOOD_<station>_water_level_altimetry.nc
    Precipitation/                   -> EO4FLOOD_Precipitation_<product>_braa.nc
    multi-mission_water_level/       -> EO4FLOOD_braa_*_mmwl.nc
"""

import argparse
from pathlib import Path
import numpy as np
import xarray as xr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Folders to inspect (only folders that actually exist are processed).
INSPECT_FOLDERS = [
    "water_level/water_level_at_VS",
    "Precipitation",
    "water_level/multi-mission_water_level",
    "water_level/multi-mission_water_surface_slope",
]


def _summarise_variable(da):
    """Return a short summary string for an xarray DataArray."""
    try:
        vals = da.values
        info = f"dims={da.dims} shape={da.shape} dtype={vals.dtype}"
        attrs = {}
        for k in ("units", "long_name", "standard_name"):
            if k in da.attrs:
                attrs[k] = da.attrs[k]
        if attrs:
            info += f" attrs={attrs}"
        if np.issubdtype(vals.dtype, np.floating):
            nan_count = int(np.isnan(vals).sum())
            info += f" nan={nan_count}"
            if nan_count < vals.size:
                finite = vals[np.isfinite(vals)]
                if finite.size:
                    info += f" min={float(finite.min()):.4g} max={float(finite.max()):.4g}"
        return info
    except Exception:  # pragma: no cover - defensive
        return "<could not summarise>"


def inspect_file_detail(nc_path):
    """Print a full structured inspection of a single NetCDF file."""
    print(f"\n{'=' * 88}")
    print(f"FILE: {nc_path}")
    print(f"{'=' * 88}")
    try:
        with xr.open_dataset(nc_path, decode_times=False) as ds:
            print(f"Dimensions : {dict(ds.sizes)}")
            print(f"Coordinates: {list(ds.coords)}")

            for c in ds.coords:
                print(f"  [coord] {c}: {_summarise_variable(ds[c])}")

            if not ds.data_vars:
                print("  [data_vars] (none)")
            for v in ds.data_vars:
                print(f"  [var]    {v}: {_summarise_variable(ds[v])}")
    except Exception as exc:
        print(f"  ERROR opening file: {exc}")


def inspect_file_summary(nc_path):
    """Return a one-line summary dict for a single NetCDF file."""
    try:
        with xr.open_dataset(nc_path, decode_times=False) as ds:
            n_time = ds.sizes.get("time", 0)
            vars_list = list(ds.data_vars)
            has_wse = "wse" in vars_list
            has_precip = "Precipitation" in vars_list
            nan_info = {}
            for v in vars_list:
                try:
                    vals = ds[v].values
                    if np.issubdtype(vals.dtype, np.floating):
                        nan_info[v] = int(np.isnan(vals).sum())
                except Exception:
                    pass
            return {
                "file": nc_path.name,
                "dims": dict(ds.sizes),
                "n_time": n_time,
                "variables": vars_list,
                "has_wse": has_wse,
                "has_precipitation": has_precip,
                "nan_counts": nan_info,
            }
    except Exception as exc:
        return {"file": nc_path.name, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(
        description="Inspect Brahmaputra NetCDF datasets (read-only)."
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Print full per-file inspection (verbose). Default is summary mode.",
    )
    args = parser.parse_args()

    print("Brahmaputra NetCDF inspector")
    print(f"Base directory: {BASE_DIR}")
    print(f"Mode: {'DETAIL' if args.detail else 'SUMMARY'}\n")

    any_folder = False
    total_files = 0
    total_errors = 0

    for folder in INSPECT_FOLDERS:
        folder_path = BASE_DIR / folder
        if not folder_path.exists():
            print(f"[SKIP] Folder does not exist: {folder_path}")
            continue

        any_folder = True
        nc_files = sorted(folder_path.rglob("*.nc"))
        total_files += len(nc_files)

        print(f">>> Folder: {folder}  ->  {len(nc_files)} .nc file(s)")

        if args.detail:
            for nc_path in nc_files:
                inspect_file_detail(nc_path)
        else:
            # Summary mode: print one line per file, compact.
            for nc_path in nc_files:
                info = inspect_file_summary(nc_path)
                if "error" in info:
                    total_errors += 1
                    print(f"  [ERROR] {info['file']}: {info['error']}")
                else:
                    parts = [
                        info["file"],
                        f"dims={info['dims']}",
                        f"time={info['n_time']}",
                        f"vars={','.join(info['variables'])}",
                    ]
                    if info["nan_counts"]:
                        nan_str = ", ".join(
                            f"{k}={v}nan" for k, v in info["nan_counts"].items() if v
                        )
                        if nan_str:
                            parts.append(f"nan[{nan_str}]")
                    print("  " + " | ".join(parts))

    print()
    print(f"Total .nc files inspected: {total_files}")
    if total_errors:
        print(f"Errors encountered: {total_errors}")

    if not any_folder:
        print("\nNo inspectable folders were found. Check BASE_DIR and INSPECT_FOLDERS.")


if __name__ == "__main__":
    main()
