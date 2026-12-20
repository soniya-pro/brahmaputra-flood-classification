"""
satellite_figure.py
===================
Two figures of the paper: Sentinel-2 photos of the study tile before and during
the 2024 Brahmaputra flood, and the flood maps of the three satellites with the
pixel classes that the labels use (data_prep.py).

The photos in paper/source_images/ are from NASA GIBS (layer
HLS_S30_Nadir_BRDF_Adjusted_Reflectance, true colour) and are shown unchanged.
They illustrate the site; no model uses them.

Output: paper/figures/fig6_satellites and fig7_photos, .png (600 dpi) and .pdf

Run after data_prep.py:  python satellite_figure.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import data_prep as D
from paper_outputs import MUTED, save_figure       # also sets the fonts

WEST, EAST, SOUTH, NORTH = 89.59, 89.87, 25.49, 25.92
CLASSES = [("Flooded", "#1757ac"), ("Normal river water (not used)", "#9dc8f7"),
           ("Dry land", "#eee6d3"), ("Cloud or no data", "#b5b5b5")]
FLOOD, RIVER, DRY, MISSING = range(4)
MAPS = [("From S1", "S1", "20241008", "(a) Sentinel-1 radar, 8 October 2024"),
        ("From VIIRS", "VIIRS", "20241008_20241011", "(b) VIIRS, 8–11 October 2024"),
        ("From S2", "S2", "20241015", "(c) Sentinel-2 optical, 15 October 2024")]


def classes(values, lat, lon, source, river):
    """Pixel classes as used for the labels."""
    out = np.full(values.shape, MISSING, "uint8")
    out[np.isin(values, list(D.FLOOD_CLASSES[source]["dry"]))] = DRY
    out[np.isin(values, list(D.FLOOD_CLASSES[source]["flood"]))] = FLOOD
    if source == "VIIRS":
        out[values == D.NORMAL_WATER] = RIVER
    else:
        out[(out != MISSING) & ~river.land(lat, lon)] = RIVER
    return out


PHOTOS = [("2024-01-04", "(a) 4 January 2024"), ("2024-10-20", "(b) 20 October 2024")]


def photos():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 3.0), sharey=True, layout="constrained")
    for ax, (day, title) in zip(axes, PHOTOS):
        image = plt.imread(D.BASE_DIR / "paper" / "source_images" / f"s2_{day}.png")
        ax.imshow(image[..., :3], extent=[WEST, EAST, SOUTH, NORTH],
                  aspect=1 / np.cos(np.radians(25.7)))
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel("Longitude (°E)")
        ax.set_xticks([89.6, 89.7, 89.8])
        ax.spines[["top", "right"]].set_visible(True)
    axes[0].set_ylabel("Latitude (°N)")
    save_figure("fig7_photos", fig)


def main():
    photos()
    river = D.RiverMap(D.viirs_paths())
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.9), sharey=True, layout="constrained")
    for ax, (folder, source, stamp, title) in zip(axes, MAPS):
        path = next((D.FLOOD_DIR / folder).rglob(f"*_braa_{stamp}_*.tif"))
        values, lat, lon = D.read_axes(path)
        j, i = (lat > SOUTH) & (lat < NORTH), (lon > WEST) & (lon < EAST)
        step = 3 if source == "S2" else 1                         # 10 m to 30 m
        shown = classes(values[j][:, i], lat[j], lon[i], source, river)[::step, ::step]
        ax.imshow(shown, cmap=ListedColormap([c for _, c in CLASSES]), vmin=-0.5, vmax=3.5,
                  extent=[lon[i].min(), lon[i].max(), lat[j].min(), lat[j].max()],
                  aspect=1 / np.cos(np.radians(25.7)), interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel("Longitude (°E)")
        ax.set_xticks([89.6, 89.7, 89.8])
        ax.spines[["top", "right"]].set_visible(True)
        print(path.name, {name: f"{(shown == k).mean():.1%}" for k, (name, _) in enumerate(CLASSES)})
    axes[0].set_ylabel("Latitude (°N)")
    fig.legend(handles=[Patch(facecolor=c, edgecolor=MUTED, linewidth=0.4, label=n) for n, c in CLASSES],
               loc="outside lower center", ncols=4, frameon=False)
    save_figure("fig6_satellites", fig)


if __name__ == "__main__":
    main()
