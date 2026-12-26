"""Link radar pixels and the ground with the image's own geometry (RPC) and an elevation model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

from .slc import pixel_of

DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
COVER_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{0}_Map.tif"
MAP_CRS = "EPSG:32628"
COARSE = 32  # radar pixels per cell of the shift field


@dataclass(frozen=True)
class Ground:
    """A north-up map grid with its heights (above the ellipsoid) and land cover."""

    x0: float  # left edge, metres
    y0: float  # top edge, metres
    step: float
    height: np.ndarray
    cover: np.ndarray
    lon: np.ndarray
    lat: np.ndarray

    @property
    def transform(self):
        return rasterio.transform.from_origin(self.x0, self.y0, self.step, self.step)


def _tile(lon: float, lat: float, size: int) -> tuple[int, int]:
    return math.floor(lon / size) * size, math.floor(lat / size) * size


def _sample(url: str, lon: np.ndarray, lat: np.ndarray, method: int) -> np.ndarray:
    pad = 0.002
    path = f"/vsicurl/{url}" if url.startswith("http") else url
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(path) as src:
        box = from_bounds(lon.min() - pad, lat.min() - pad, lon.max() + pad, lat.max() + pad, src.transform)
        box = box.round_offsets().round_lengths()
        data = src.read(1, window=box)
        t = src.window_transform(box)
    col = ((lon - t.c) / t.a - 0.5).astype(np.float32)
    row = ((lat - t.f) / t.e - 0.5).astype(np.float32)
    return cv2.remap(data, col, row, method, borderMode=cv2.BORDER_REPLICATE)


def read_ground(lon: float, lat: float, width: float, height: float, step: float = 10.0, geoid: float = 0.0) -> Ground:
    """Heights and land cover of a box (metres) around a point. The box must stay in one 1-degree tile."""
    forward = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)
    x, y = forward.transform(lon, lat)
    x0, y0 = round((x - width / 2) / step) * step, round((y + height / 2) / step) * step
    xs = x0 + (np.arange(round(width / step)) + 0.5) * step
    ys = y0 - (np.arange(round(height / step)) + 0.5) * step
    lons, lats = forward.transform(*np.meshgrid(xs, ys), direction="INVERSE")
    a, b = _tile(lon, lat, 1)
    name = lambda v, pos, neg, n: f"{pos if v >= 0 else neg}{abs(v):0{n}d}"
    dem = DEM_URL.format(f"Copernicus_DSM_COG_10_{name(b, 'N', 'S', 2)}_00_{name(a, 'E', 'W', 3)}_00_DEM")
    a, b = _tile(lon, lat, 3)
    cover = COVER_URL.format(f"{name(b, 'N', 'S', 2)}{name(a, 'E', 'W', 3)}")
    heights = _sample(dem, lons, lats, cv2.INTER_LINEAR) + np.float32(geoid)
    return Ground(x0, y0, step, heights, _sample(cover, lons, lats, cv2.INTER_NEAREST), lons, lats)


def radar_position(ground: Ground, rpcs, row0: int = 0, col0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Row and column in the image window for every map cell."""
    rows, cols = pixel_of(rpcs, ground.lon, ground.lat, ground.height)
    return (rows - row0).astype(np.float32), (cols - col0).astype(np.float32)


def layover(rows: np.ndarray, cols: np.ndarray, step: float) -> np.ndarray:
    """Cells on slopes that face the radar so steeply that several places share one pixel.

    Walking away from the radar the row number must grow; where it does not, the slope is folded over.
    """
    gy, gx = np.gradient(cv2.GaussianBlur(rows, (0, 0), 1.5))
    ay, ax = np.gradient(cols)
    away = np.array([ay.mean(), -ax.mean()])  # at right angles to the flight path, on the map
    away /= np.hypot(*away)
    slope = gx * away[0] + gy * away[1]
    sign = np.sign(np.median(slope))
    folded = sign * slope <= 0.15 * abs(np.median(slope))
    return cv2.dilate(folded.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def shift_field(master_pos, other_pos, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Shift (rows, cols) between two windows over the master window, one value per COARSE pixels.

    The two orbits are never the same, so high ground shifts more than low ground. The elevation
    model gives this pattern; one constant for the whole scene would be wrong by up to 4 pixels here.
    """
    n = shape[0] // COARSE, shape[1] // COARSE
    r, c = np.floor(master_pos[0] / COARSE).astype(int), np.floor(master_pos[1] / COARSE).astype(int)
    ok = (r >= 0) & (r < n[0]) & (c >= 0) & (c < n[1])
    index = r[ok] * n[1] + c[ok]
    count = np.bincount(index, minlength=n[0] * n[1]).reshape(n).astype(np.float32)
    out = []
    for m, o in zip(master_pos, other_pos):
        total = np.bincount(index, (o - m)[ok], minlength=n[0] * n[1]).reshape(n).astype(np.float32)
        weight = cv2.GaussianBlur(count, (0, 0), 1.0) + 1e-6 * cv2.GaussianBlur(count, (0, 0), 12.0) + 1e-12
        value = cv2.GaussianBlur(total, (0, 0), 1.0) + 1e-6 * cv2.GaussianBlur(total, (0, 0), 12.0)
        out.append(value / weight)
    return out[0], out[1]


def enlarge(field: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Coarse field to one value per radar pixel."""
    r = ((np.arange(shape[0], dtype=np.float32) + 0.5) / COARSE - 0.5)[:, None].repeat(shape[1], 1)
    c = ((np.arange(shape[1], dtype=np.float32) + 0.5) / COARSE - 0.5)[None].repeat(shape[0], 0)
    return cv2.remap(field.astype(np.float32), c, r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def orbit_offset(point: np.ndarray, first: tuple, other: tuple) -> float:
    """Distance of ``other`` from the ``first`` orbit at right angles to the line of sight, metres, with sign.

    ``point`` is a place on the ground in Earth-fixed metres. The difference between the offsets of two
    images is the perpendicular baseline of that pair.
    """
    def beside(track):
        x, v = track
        i = int(np.argmin(np.abs(((point - x) * v).sum(1))))
        return x[i] + v[i] * ((point - x[i]) @ v[i]) / (v[i] @ v[i]), v[i] / np.linalg.norm(v[i])

    here, along = beside(first)
    there, _ = beside(other)
    sight = (point - here) / np.linalg.norm(point - here)
    return float((there - here) @ np.cross(sight, along))
