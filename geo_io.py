"""
geo_io.py
=========
Dependency-light GeoTIFF reader for the EO4FLOOD Brahmaputra flood products.

Why this module exists
----------------------
The project originally used ``rasterio``.  On this machine ``rasterio`` and
``torch`` cannot be loaded because Windows Smart App Control blocks unsigned
native binaries::

    ImportError: DLL load failed while importing _base:
    An Application Control policy has blocked this file.

This module therefore reads GeoTIFF files with Pillow (pure Python + the
bundled libtiff) and reconstructs the georeferencing from the GeoTIFF tags
(``ModelPixelScale`` 33550, ``ModelTiepoint`` 33922, ``ModelTransformation``
34264, ``GeoKeyDirectory`` 34735, ``GeoAsciiParams`` 34737, ``GDAL_NODATA``
42113).  If ``rasterio`` *is* importable on another machine it is used
automatically, so the same code runs everywhere.

Public API
----------
    read_raster(path)            -> (array, profile)
    RasterProfile                -> simple dataclass with georeferencing
    available_backends()         -> list of usable raster backends
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import struct
import numpy as np

try:  # Pillow is required for the fallback backend.
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # EO4FLOOD S2 mosaics are ~125 Mpx.
    PIL_AVAILABLE = True
except Exception:  # pragma: no cover
    PIL_AVAILABLE = False

try:
    import rasterio  # noqa: F401
    RASTERIO_AVAILABLE = True
except Exception:
    RASTERIO_AVAILABLE = False


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
@dataclass
class RasterProfile:
    """Georeferencing information for a raster band."""

    width: int
    height: int
    dtype: str = "uint8"
    nodata: float | None = None
    crs: str = "EPSG:4326"
    transform: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # (a, b, c, d, e, f) GDAL order
    bounds: tuple = (0.0, 0.0, 0.0, 0.0)  # (west, south, east, north)
    resolution: tuple = (0.0, 0.0)
    source: str = ""
    metadata: dict = field(default_factory=dict)

    def xy(self, row: int, col: int) -> tuple[float, float]:
        """Geographic coordinates of the *centre* of a pixel."""
        a, b, c, d, e, f = self.transform
        x = a * (col + 0.5) + b * (row + 0.5) + c
        y = d * (col + 0.5) + e * (row + 0.5) + f
        return x, y

    def lonlat_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lon, lat) coordinate arrays with the raster shape."""
        a, b, c, d, e, f = self.transform
        rows = np.arange(self.height, dtype="float64")
        cols = np.arange(self.width, dtype="float64")
        cc, rr = np.meshgrid(cols, rows)
        x = a * (cc + 0.5) + b * (rr + 0.5) + c
        y = d * (cc + 0.5) + e * (rr + 0.5) + f
        return x, y

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "dtype": self.dtype,
            "nodata": self.nodata,
            "crs": self.crs,
            "transform": list(self.transform),
            "bounds": list(self.bounds),
            "resolution": list(self.resolution),
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------
def available_backends() -> list[str]:
    backends = []
    if RASTERIO_AVAILABLE:
        backends.append("rasterio")
    if PIL_AVAILABLE:
        backends.append("pillow")
    return backends


def _decode_ascii_params(tags: dict) -> str:
    raw = tags.get(34737)
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("ascii", "ignore")
    if isinstance(raw, str):
        return raw
    try:
        return bytes(raw).decode("ascii", "ignore")
    except Exception:
        return ""


def _geo_crs(tags: dict) -> str:
    """Best-effort CRS description from the GeoTIFF key directory."""
    ascii_params = _decode_ascii_params(tags)
    if ascii_params:
        # GDAL writes "WGS 84|" in GeoAsciiParams for EPSG:4326 here.
        if "WGS" in ascii_params.upper():
            return "EPSG:4326"
    try:
        key_dir = tags.get(34735)
        if key_dir is not None:
            n_keys = int(key_dir[3])
            for i in range(n_keys):
                base = 4 + i * 4
                key_id, tiff_tag, count, offset = key_dir[base:base + 4]
                if key_id == 3072:  # ProjectedCSTypeGeoKey
                    if offset == 4326 or offset == 32646 or offset == 32647:
                        return f"EPSG:{int(offset)}"
                if key_id == 2048:  # GeographicTypeGeoKey
                    if offset == 4326:
                        return "EPSG:4326"
    except Exception:
        pass
    return "EPSG:4326"


def _transform_from_tags(tags: dict, width: int, height: int):
    """Build the GDAL-style affine transform from GeoTIFF tags."""
    # ModelTransformation (34264) has priority: it encodes rotation.
    mt = tags.get(34264)
    if mt is not None:
        vals = [float(v) for v in np.asarray(mt, dtype="float64").ravel()[:16]]
        if len(vals) == 16:
            a, b, c, d, e, f = vals[0], vals[1], vals[3], vals[4], vals[5], vals[7]
            return (a, b, c, d, e, f)

    scale = tags.get(33550)
    tie = tags.get(33922)
    sx = sy = 1.0
    if scale is not None:
        s = [float(v) for v in np.asarray(scale, dtype="float64").ravel()]
        if len(s) >= 2:
            sx, sy = s[0], s[1]

    ox = oy = 0.0
    if tie is not None:
        t = [float(v) for v in np.asarray(tie, dtype="float64").ravel()]
        if len(t) >= 6:
            # ModelTiepoint: (i, j, k, x, y, z) - raster -> model space.
            ox, oy = t[3], t[4]
            if t[0] != 0 or t[1] != 0:
                # Anchor is not the upper-left corner: convert to origin.
                ox = t[3] - t[0] * sx
                oy = t[4] + t[1] * sy

    a, b, c = sx, 0.0, ox
    d, e, f = 0.0, -sy, oy
    return (a, b, c, d, e, f)


def _read_with_pillow(path: Path):
    with Image.open(path) as im:
        tags = dict(im.tag_v2)
        width, height = im.size
        # Palette images are read as the raw palette indices, which is what the
        # EO4FLOOD class codes (17/20/30/99/200) are stored in.
        arr = np.array(im)
        if arr.ndim == 3:
            arr = arr[..., 0]

    arr = np.asarray(arr)
    dtype = arr.dtype

    nodata = None
    if 42113 in tags:
        nodata = float(tags[42113])
    if nodata is None and 339 in tags and int(tags[339]) == 1:
        nodata = 0.0

    transform = _transform_from_tags(tags, width, height)
    a, b, c, d, e, f = transform
    west = c
    north = f
    east = a * width + b * height + c
    south = d * width + e * height + f
    bounds = (min(west, east), min(south, north), max(west, east), max(south, north))
    resolution = (abs(a), abs(e))

    profile = RasterProfile(
        width=width,
        height=height,
        dtype=str(dtype),
        nodata=nodata,
        crs=_geo_crs(tags),
        transform=transform,
        bounds=bounds,
        resolution=resolution,
        source=str(path),
        metadata={"backend": "pillow", "tags": {int(k): str(v)[:200] for k, v in tags.items()}},
    )
    return arr, profile


def _read_with_rasterio(path: Path):
    import rasterio  # local import: optional dependency

    with rasterio.open(path) as ds:
        arr = ds.read(1)
        profile = RasterProfile(
            width=ds.width,
            height=ds.height,
            dtype=str(arr.dtype),
            nodata=ds.nodata,
            crs=str(ds.crs),
            transform=tuple(ds.transform)[:6],
            bounds=tuple(ds.bounds),
            resolution=(abs(ds.transform.a), abs(ds.transform.e)),
            source=str(path),
            metadata={"backend": "rasterio", "count": ds.count},
        )
    return arr, profile


def read_raster(path, prefer: str | None = None):
    """Read the first band of a GeoTIFF.

    Parameters
    ----------
    path : str | Path
        Raster file to read.
    prefer : {"rasterio", "pillow"}, optional
        Force a specific backend.  By default rasterio is used when it can be
        imported, otherwise the Pillow-based reader is used.

    Returns
    -------
    (array, profile)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if prefer == "rasterio" and RASTERIO_AVAILABLE:
        return _read_with_rasterio(path)
    if prefer == "pillow" and PIL_AVAILABLE:
        return _read_with_pillow(path)

    if RASTERIO_AVAILABLE:
        try:
            return _read_with_rasterio(path)
        except Exception:
            pass
    if PIL_AVAILABLE:
        return _read_with_pillow(path)
    raise RuntimeError(
        "No raster backend available - install rasterio or Pillow."
    )


# ---------------------------------------------------------------------------
# Grid helpers (used for reprojection onto the analysis grid)
# ---------------------------------------------------------------------------
def cell_centres(profile: RasterProfile) -> tuple[np.ndarray, np.ndarray]:
    """1-D arrays of the pixel-centre coordinates (lon and lat)."""
    a, b, c, d, e, f = profile.transform
    cols = np.arange(profile.width, dtype="float64")
    rows = np.arange(profile.height, dtype="float64")
    lon = a * (cols + 0.5) + b * 0.0 + c
    lat = d * 0.0 + e * (rows + 0.5) + f
    return lon, lat


def sample_grid(source_lon: np.ndarray, source_lat: np.ndarray,
                source_values: np.ndarray,
                target_lon: np.ndarray, target_lat: np.ndarray) -> np.ndarray:
    """Nearest-neighbour sampling of a 2-D field onto a (lon, lat) point set.

    Parameters
    ----------
    source_lon, source_lat : 1-D arrays
        Coordinate vectors of the source grid (must be monotonic).
    source_values : 2-D array, shape (len(source_lat), len(source_lon))
    target_lon, target_lat : 1-D arrays
        Coordinates to sample.

    Returns
    -------
    1-D array of sampled values (NaN outside the source domain).
    """
    lon_i = _index_of(source_lon, target_lon)
    lat_i = _index_of(source_lat, target_lat)

    out = np.full(len(target_lon), np.nan, dtype="float64")
    valid = (lon_i >= 0) & (lat_i >= 0)
    if valid.any():
        out[valid] = source_values[lat_i[valid], lon_i[valid]]
    return out


def _index_of(axis: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Index of the nearest axis element for each target (-1 when outside)."""
    axis = np.asarray(axis, dtype="float64")
    if axis.size == 0:
        return np.full(len(targets), -1, dtype="int64")
    ascending = axis[-1] >= axis[0]
    ax = axis if ascending else axis[::-1]
    idx = np.searchsorted(ax, targets)  # insertion positions
    idx_c = np.clip(idx, 1, ax.size - 1)
    left = ax[idx_c - 1]
    right = ax[idx_c]
    pick_left = np.abs(targets - left) <= np.abs(right - targets)
    nearest = np.where(pick_left, idx_c - 1, idx_c)
    nearest = np.clip(nearest, 0, ax.size - 1)
    inside = (targets >= ax[0] - 1e-9) & (targets <= ax[-1] + 1e-9)
    nearest = np.where(inside, nearest, -1)
    if not ascending:
        nearest = np.where(inside, ax.size - 1 - nearest, -1)
    return nearest.astype("int64")


def resample_to_grid(source_values: np.ndarray,
                     source_lon: np.ndarray,
                     source_lat: np.ndarray,
                     target_lon: np.ndarray,
                     target_lat: np.ndarray) -> np.ndarray:
    """Nearest-neighbour resampling of a 2-D field onto a 2-D target grid.

    The target grid is defined by the 1-D coordinate vectors ``target_lon``
    and ``target_lat`` (both ascending).  Returns a 2-D array of shape
    ``(len(target_lat), len(target_lon))``.
    """
    lon_i = _index_of(source_lon, target_lon)
    lat_i = _index_of(source_lat, target_lat)
    out = np.full((len(target_lat), len(target_lon)), np.nan, dtype="float64")
    if (lon_i >= 0).all() and (lat_i >= 0).all():
        out[:, :] = source_values[np.ix_(lat_i, lon_i)]
    else:
        for j, li in enumerate(lat_i):
            if li < 0:
                continue
            for i, oi in enumerate(lon_i):
                if oi < 0:
                    continue
                out[j, i] = source_values[li, oi]
    return out


def grid_cell_area_deg2(resolution_deg: float, lat_center_deg: float) -> float:
    """Approximate ground area (km^2) of a lat/lon grid cell."""
    r = 6371.0088  # mean Earth radius in km
    lat_r = math.radians(lat_center_deg)
    d_lat = resolution_deg * (math.pi / 180.0)
    d_lon = resolution_deg * (math.pi / 180.0)
    height = d_lat * r
    width = d_lon * r * math.cos(lat_r)
    return abs(width * height)
