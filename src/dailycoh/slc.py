"""Read parts of ICEYE single look complex (SLC) images over the network."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.transform import RPCTransformer
from rasterio.windows import Window

ROOT = "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/data/stacks/tenerife"

# Same satellite (X53), same track, one image every 24 hours: 11 to 26 February 2026
STACK = [f"ICEYE_{name}_X53_SM" for name in (
    "ETH0SV_20260211T021259Z_8798324", "ETH0SV_20260212T021302Z_8807573", "ETH0ST_20260213T021305Z_8818363",
    "ETH0ST_20260214T021307Z_8833917", "ETH0ST_20260215T021311Z_8845141", "ETH0SS_20260216T021313Z_8850410",
    "ETH0ST_20260217T021316Z_8858968", "ETH0ST_20260218T021319Z_8865667", "ETH0SK_20260219T021322Z_8871777",
    "ETH0SK_20260220T021324Z_8887186", "ETH0SK_20260221T021326Z_8911540", "ETH0SK_20260222T021329Z_8934050",
    "ETH0SK_20260223T021332Z_8955624", "ETH0SK_20260224T021333Z_8969467", "ETH0SS_20260225T021336Z_8980777",
    "ETH0SK_20260226T021339Z_8992815")]


@dataclass(frozen=True)
class Patch:
    """A window of an image. Rows run across the track (range), columns along it (azimuth)."""

    data: np.ndarray  # complex64, amplitude in calibrated units (|data|^2 = beta0-like power)
    row0: int
    col0: int
    rpcs: object
    range_spacing: float
    azimuth_spacing: float
    track: tuple[np.ndarray, np.ndarray]  # satellite positions and velocities, metres, Earth-fixed


def day(name: str) -> str:
    d = name.split("_")[2]
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def to_complex(dn: np.ndarray, scales, offsets) -> np.ndarray:
    """Band 1 holds the amplitude, band 2 the phase, both as scaled integers."""
    amplitude = dn[0].astype(np.float32) * np.float32(scales[0]) + np.float32(offsets[0])
    phase = dn[1].astype(np.float32) * np.float32(scales[1]) + np.float32(offsets[1])
    return amplitude * np.exp(1j * phase, dtype=np.complex64)


def pixel_of(rpcs, lon, lat, height) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of ground points; the height matters a lot in the mountains."""
    with RPCTransformer(rpcs) as t:
        rows, cols = t.rowcol(np.ravel(lon), np.ravel(lat), zs=np.ravel(height), op=lambda v: v)
    return np.asarray(rows, float).reshape(np.shape(lon)), np.asarray(cols, float).reshape(np.shape(lon))


def read(name: str, lon: float, lat: float, height: float, shape: tuple[int, int], root: str = ROOT,
         tries: int = 4) -> Patch:
    """Read ``shape`` pixels centred on a ground point."""
    path = f"{root}/{name}/{name}_SLC.tif"
    path = f"/vsicurl/{path}" if path.startswith("http") else path
    for attempt in range(tries):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(path) as src:
                meta = json.loads(src.tags()["ICEYE_PROPERTIES"])
                row, col = pixel_of(src.rpcs, np.array([lon]), np.array([lat]), np.array([height]))
                states = meta["iceye:orbit_states"]
                r0, c0 = round(float(row[0])) - shape[0] // 2, round(float(col[0])) - shape[1] // 2
                dn = src.read(window=Window(c0, r0, shape[1], shape[0]), boundless=True, fill_value=0)
                data = to_complex(dn, src.scales, src.offsets) * np.float32(np.sqrt(meta["iceye:calibration_factor"]))
                return Patch(data, r0, c0, src.rpcs, meta["sar:pixel_spacing_range"], meta["sar:pixel_spacing_azimuth"],
                             (np.array([v["position"] for v in states]), np.array([v["velocity"] for v in states])))
        except rasterio.errors.RasterioError:
            if attempt == tries - 1:
                raise
            time.sleep(5)
