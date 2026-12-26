"""Numbers and maps: what lowers the coherence, and on which day did the ground really change?"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.rpc import RPC

from . import geometry as geo
from . import stack
from .coherence import coherence

COVER = {10: "trees", 20: "shrubs", 30: "grass", 60: "bare ground"}
BAND = 200  # metres of height
VISIBLE = 0.3  # a change can only be seen where the pair should show at least this coherence
DROP = 0.6  # changed = below this share of the expected coherence
FIXED_LIMIT = 0.4  # the simple rule for comparison: coherence with the previous day below this = changed
LOOK_BACK = 3  # compare a new image with the best of the last three days
CALM_UNTIL = "2026-02-25"  # that image was taken at 02:13, before most of the rain of the 25th


def days_apart(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def place(field: np.ndarray, position) -> np.ndarray:
    """Radar grid to map grid; NaN outside the image."""
    return cv2.remap(field, position[1], position[0], cv2.INTER_LINEAR, borderValue=float("nan"))


def write_map(path: Path, field: np.ndarray, ground: geo.Ground) -> None:
    """GeoTIFF in percent, 255 = no data."""
    data = np.where(np.isfinite(field), np.clip(np.round(np.nan_to_num(field) * 100), 0, 254), 255).astype(np.uint8)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype="uint8",
                       nodata=255, crs=geo.MAP_CRS, transform=ground.transform, compress="deflate") as dst:
        dst.write(data, 1)


# 1. Coherence of every pair ------------------------------------------------------------------------------


def _row(job) -> str:
    """All pairs that start with one image. Runs in its own process."""
    data, target, first, numbers, position, shape = job
    store = np.lib.format.open_memmap(target, mode="r+")
    a = stack.load(data / f"{first}.npy")
    for number, second in numbers:
        field = place(coherence(a, stack.load(data / f"{second}.npy")), position)
        store[number] = np.where(np.isfinite(field), np.round(np.nan_to_num(field) * 250), 255).astype(np.uint8)
    store.flush()
    return first


def all_pairs(data: Path, target: Path, days: list[str], position, workers: int) -> list[tuple[str, str]]:
    """The slow part, therefore kept: delete ``target`` to compute it again."""
    pairs = list(combinations(days, 2))
    if target.exists():
        print(f"using {target}")
        return pairs
    shape, part = position[0].shape, target.with_suffix(".part")
    np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(len(pairs), *shape)).flush()
    jobs = [(data, part, a, [(i, b) for i, (x, b) in enumerate(pairs) if x == a], position, shape) for a in days[:-1]]
    with ProcessPoolExecutor(workers) as pool:
        for name in pool.map(_row, jobs):
            print(f"pairs with {name} done", flush=True)
    part.replace(target)
    return pairs


# 2. What coherence should a pair have if nothing happened? ----------------------------------------------


def design(pairs, orbit: dict[str, float]) -> np.ndarray:
    """One line per pair: constant, distance between the orbits in 100 m, days between the images."""
    return np.array([[1.0, abs(orbit[a] - orbit[b]) / 100, days_apart(a, b)] for a, b in pairs])


def fit(values: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """coherence = c * p^(orbit distance / 100 m) * q^days, fitted on the logarithm. Returns ln c, ln p, ln q."""
    logs = np.log(np.maximum(values, 0.02)).reshape(len(values), -1)
    return (np.linalg.pinv(lines) @ logs).reshape(3, *values.shape[1:]).astype(np.float32)


def expect(model: np.ndarray, line: np.ndarray) -> np.ndarray:
    return np.exp(np.tensordot(line.astype(np.float32), model, 1))


def explained(values: np.ndarray, lines: np.ndarray, use: list[int]) -> float:
    """Share of the ups and downs (R2) that the chosen columns explain."""
    y = np.log(values)
    part = lines[:, [0, *use]]
    left = y - part @ np.linalg.lstsq(part, y, rcond=None)[0]
    return float(1 - (left**2).sum() / ((y - y.mean()) ** 2).sum())


# 3. Which day is different? ------------------------------------------------------------------------------


def best_partner(day: str, days: list[str], orbit: dict[str, float]) -> str:
    earlier = [d for d in days if 0 < days_apart(d, day) <= LOOK_BACK]
    return min(earlier, key=lambda d: abs(orbit[d] - orbit[day]))


def changed_share(seen: np.ndarray, expected: np.ndarray, where: np.ndarray) -> float:
    """Share of the ground that lost far more coherence than orbit distance and time explain."""
    use = where & (expected >= VISIBLE)
    return float((seen[use] < DROP * expected[use]).mean()) if use.sum() >= 200 else float("nan")


def run(data: Path, outputs: Path, results: Path, workers: int = 2) -> dict:
    outputs.mkdir(parents=True, exist_ok=True), results.mkdir(parents=True, exist_ok=True)
    log = json.loads((data / "shifts.json").read_text())
    days, orbit = [r["day"] for r in log], {r["day"]: r["orbit"] for r in log}
    ground = stack.ground()
    where = np.load(data / "position.npz")
    position = geo.radar_position(ground, RPC(**json.loads(str(where["rpc"]))), int(where["row0"]), int(where["col0"]))
    pairs = all_pairs(data, outputs / "pairs.npy", days, position, workers)
    return summarise(data, outputs, results, days, orbit, ground, position, pairs)


def summarise(data, outputs, results, days, orbit, ground, position, pairs) -> dict:
    store = np.load(outputs / "pairs.npy", mmap_mode="r")
    usable = (store != 255).all(0) & ~geo.layover(*position, ground.step)
    lines = design(pairs, orbit)
    calm = np.array([b <= CALM_UNTIL for _, b in pairs])
    flat = np.stack([store[i][usable] for i in range(len(pairs))]).astype(np.float32) / 250  # pairs x cells
    cover, height = ground.cover[usable], (ground.height - stack.GEOID)[usable]

    medians = {name: np.array([np.median(v[cover == k]) for v in flat]) for k, name in COVER.items() if (cover == k).any()}
    with open(results / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["first", "second", "days", "orbit_distance_m", *medians])
        for i, (a, b) in enumerate(pairs):
            w.writerow([a, b, int(lines[i, 2]), round(lines[i, 1] * 100), *(f"{medians[n][i]:.3f}" for n in medians)])
    causes = {}
    for name, m in medians.items():
        c, p, q = np.exp(fit(m[calm][:, None], lines[calm])[:, 0])
        causes[name] = dict(at_best=round(float(c), 2), lost_per_100_m_orbit_distance=round(float(1 - p), 3),
                            lost_per_day=round(float(1 - q), 3), explained_by_orbit_and_time=round(explained(m[calm], lines[calm], [1, 2]), 2),
                            explained_by_orbit_alone=round(explained(m[calm], lines[calm], [1]), 2),
                            explained_by_time_alone=round(explained(m[calm], lines[calm], [2]), 2))

    table, edges = [], np.arange(1000, 3800, BAND)
    for day in days[1:]:
        partner = best_partner(day, days, orbit)
        i = pairs.index((partner, day))
        others = calm & np.array([day not in pair for pair in pairs])  # the day itself must not teach the model
        expected = expect(fit(flat[others], lines[others]), lines[i])
        row = dict(day=day, compared_with=partner, orbit_distance_m=round(lines[i, 1] * 100),
                   changed=changed_share(flat[i], expected, np.ones(len(cover), bool)),
                   fixed_limit=float((flat[pairs.index((days[days.index(day) - 1], day))] < FIXED_LIMIT).mean()))
        row |= {name: changed_share(flat[i], expected, cover == k) for k, name in COVER.items()}
        row |= {f"{lo}-{lo + BAND} m": changed_share(flat[i], expected, (height >= lo) & (height < lo + BAND)) for lo in edges}
        table.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        full = np.full(usable.shape, np.nan, np.float32)
        full[usable] = np.where(expected >= VISIBLE, flat[i] / expected, np.nan)
        write_map(outputs / f"against_expected_{day}.tif", full, ground)
        full[usable] = flat[i]
        write_map(outputs / f"coherence_{partner}_{day}.tif", full, ground)
    with open(results / "days.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader(), w.writerows(table)
    with open(results / "last_day_by_height.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["height_m", "all", *COVER.values()])
        for lo in edges:  # inside each land cover, because forest grows low and bare ground lies high
            band = (height >= lo) & (height < lo + BAND)
            shares = [changed_share(flat[i], expected, band)] + [changed_share(flat[i], expected, band & (cover == k)) for k in COVER]
            w.writerow([f"{lo}-{lo + BAND}", *(f"{v:.3f}" for v in shares)])
    quiet = [r["changed"] for r in table if r["day"] <= CALM_UNTIL]
    summary = dict(cells=int(usable.sum()), pairs=len(pairs), calm_pairs=int(calm.sum()), causes=causes,
                   changed_on_calm_days=dict(median=round(float(np.median(quiet)), 4), highest=max(quiet)),
                   changed_last_day=table[-1]["changed"])
    (results / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    np.savez_compressed(outputs / "ground.npz", height=(ground.height - stack.GEOID).astype(np.float32), usable=usable)
    first = stack.load(data / f"{days[0]}.npy")
    brightness = 10 * np.log10(cv2.blur(np.abs(first) ** 2, (13, 9)) + 1e-9)
    np.save(outputs / "brightness.npy", place(brightness, position).astype(np.float16))
    return summary
