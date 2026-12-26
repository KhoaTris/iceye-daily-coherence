"""Download the stack and put every day on the grid of the first day."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from pyproj import Transformer

from . import geometry as geo
from . import slc
from .coherence import offset

# Teide: summit, lava, caldera floor and the pine forest on the north slope
LON, LAT, WIDTH, HEIGHT = -16.632, 28.285, 14000, 14000
SHAPE = (7168, 8192)
GEOID = 46.0  # height of the elevation model's zero above the ellipsoid, see README


def ground(step: float = 10.0) -> geo.Ground:
    return geo.read_ground(LON, LAT, WIDTH, HEIGHT, step, GEOID)


def residual(master: np.ndarray, other: np.ndarray, block: int = 512, min_quality: float = 20) -> np.ndarray:
    """What the orbit and the elevation model leave: [[r, c, height of the match], ...] for many blocks."""
    found = []
    for r in range(0, master.shape[0] - block + 1, block):
        for c in range(0, master.shape[1] - block + 1, block):
            view = np.s_[r : r + block, c : c + block]
            found.append(offset(master[view], other[view]))
    found = np.array(found)
    return found[found[:, 2] >= min_quality]


def resample(image: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Read ``image`` at master position plus shift, with an 8 x 8 Lanczos kernel."""
    r, c = np.mgrid[0 : rows.shape[0], 0 : rows.shape[1]].astype(np.float32)
    r, c = r + rows, c + cols
    real, imag = (cv2.remap(p, c, r, cv2.INTER_LANCZOS4) for p in (image.real.copy(), image.imag.copy()))
    return real + 1j * imag


def save(path: Path, image: np.ndarray) -> None:
    np.save(path, np.stack([image.real, image.imag]).astype(np.float16))


def load(path: Path) -> np.ndarray:
    parts = np.load(path).astype(np.float32)
    return parts[0] + 1j * parts[1]


def build(folder: Path, names: list[str] = slc.STACK, shape: tuple[int, int] = SHAPE, root: str = slc.ROOT) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    g = ground(30.0)
    middle = float(g.height[g.height.shape[0] // 2, g.height.shape[1] // 2])
    first = slc.read(names[0], LON, LAT, middle, shape, root)
    save(folder / f"{slc.day(names[0])}.npy", first.data)
    point = np.array(Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True).transform(LON, LAT, middle))
    here = geo.radar_position(g, first.rpcs, first.row0, first.col0)
    log = [dict(day=slc.day(names[0]), row=0.0, col=0.0, spread=0.0, terrain=0.0, orbit=0.0)]

    def add(name: str) -> dict:
        patch = slc.read(name, LON, LAT, middle, shape, root)
        there = geo.radar_position(g, patch.rpcs, patch.row0, patch.col0)
        field = geo.shift_field(here, there, shape)
        rows, cols = (geo.enlarge(f, shape) for f in field)
        # The orbit is good to a few centimetres, the timing of the image a little less: one constant is left
        left = residual(first.data, resample(patch.data, rows, cols))
        dr, dc = np.median(left[:, 0]), np.median(left[:, 1])
        save(folder / f"{slc.day(name)}.npy", resample(patch.data, rows + np.float32(dr), cols + np.float32(dc)))
        spread = float(1.4826 * np.median(np.hypot(left[:, 0] - dr, left[:, 1] - dc)))
        row = dict(day=slc.day(name), row=float(dr), col=float(dc), spread=spread, terrain=float(np.ptp(field[0])),
                   orbit=geo.orbit_offset(point, first.track, patch.track))
        print(f"{row['day']}: constant ({dr:+.2f}, {dc:+.2f}) px, block to block {spread:.2f} px, "
              f"terrain {row['terrain']:.1f} px, orbit {row['orbit']:+.0f} m", flush=True)
        return row

    with ThreadPoolExecutor(2) as pool:
        log += list(pool.map(add, names[1:]))
    np.savez(folder / "position.npz", row0=first.row0, col0=first.col0, rpc=json.dumps(first.rpcs.to_dict()))
    (folder / "shifts.json").write_text(json.dumps(log, indent=1))
