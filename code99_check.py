"""Is VIIRS code 99 open water?  Compare it with Sentinel-2 on the same ground.

The dataset documentation does not list code 99.  Sentinel-2 code 2 is
documented as water, so the share of water under each VIIRS code is an
independent check.  Uses the Sentinel-2 scene of the external test set
(15 October 2024) and the last VIIRS map that starts before it.

Run:  python code99_check.py   ->  clean_graphs/code99_check.json
"""
import json
import re
from pathlib import Path

import numpy as np

import data_prep as D

SCENE = "20241015"
CODES = {17: "dry land (vegetation)", 99: "read as normal open water", 200: "flooded"}


def main():
    s2_path = next(p for p in Path("Flood_extent").rglob("*.tif")
                   if "_S2_" in p.name and f"_{SCENE}_" in p.name)
    start = lambda p: re.findall(r"\d{8}", p.name)[0]
    viirs_path = max((p for p in D.viirs_paths() if start(p) <= SCENE), key=start)
    s2, lat, lon = D.read_axes(s2_path)
    viirs, vlat, vlon = D.read_axes(viirs_path)
    rows = np.flatnonzero((lat >= vlat.min()) & (lat <= vlat.max()))
    cols = np.flatnonzero((lon >= vlon.min()) & (lon <= vlon.max()))
    j = np.array([np.abs(vlat - v).argmin() for v in lat[rows]])
    i = np.array([np.abs(vlon - v).argmin() for v in lon[cols]])
    under = viirs[np.ix_(j, i)]
    scene = s2[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    clear = (scene == 1) | (scene == 2)
    result = {"sentinel2_scene": SCENE, "viirs_map": start(viirs_path), "codes": {}}
    for code, meaning in CODES.items():
        m = clear & (under == code)
        result["codes"][code] = {"meaning": meaning, "clear_sentinel2_pixels": int(m.sum()),
                                 "share_water": float((scene[m] == 2).mean())}
        print(f"VIIRS {code:<4}{meaning:<28}{m.sum():>10,} pixels   water in Sentinel-2: "
              f"{result['codes'][code]['share_water']:.1%}")
    Path("clean_graphs/code99_check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
