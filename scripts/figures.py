"""Make the README figures. Needs: pip install -e ".[figures]" and the output of `dailycoh run`."""

import csv
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("docs/images")
INK, QUIET, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                     "xtick.color": QUIET, "ytick.color": QUIET, "axes.spines.top": False, "axes.spines.right": False})
LOST = LinearSegmentedColormap.from_list("lost", [ORANGE, "#fbd9c6", "#f3f3f3", "#f3f3f3"])
LOST.set_bad("#ffffff")
CALM_DAY, STORM_DAY = "2026-02-23", "2026-02-26"
STORM_FROM = "2026-02-26"


def title(ax, text, note=""):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=20 if note else 6)
    if note:
        ax.text(0, 1.02, note, transform=ax.transAxes, color=QUIET, fontsize=9)


def read(name):
    with rasterio.open(f"outputs/{name}.tif") as src:
        data = src.read(1).astype(np.float32)
    data[data == 255] = np.nan
    return data / 100


def maps():
    bright = np.load("outputs/brightness.npy").astype(np.float32)
    ground = np.load("outputs/ground.npz")
    seen = np.isfinite(bright)
    rows, cols = np.where(seen.any(1))[0], np.where(seen.any(0))[0]
    box = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    days = {r["day"]: r for r in csv.DictReader(open("results/days.csv"))}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), gridspec_kw={"wspace": 0.05})
    lo, hi = np.nanpercentile(bright, [2, 98])
    axes[0].imshow(bright[box], cmap="gray", vmin=lo, vmax=hi)
    title(axes[0], "The radar image", "north is up, 14 km across")
    for ax, day, name in ((axes[1], CALM_DAY, "Quiet"), (axes[2], STORM_DAY, "Storm")):
        shown = ax.imshow(read(f"against_expected_{day}")[box], cmap=LOST, vmin=0, vmax=1)
        title(ax, f"{name}, {int(days[day]['compared_with'][-2:])} to {int(day[-2:])} February", f"{100 * float(days[day]['changed']):.0f}% of the ground changed")
    height = ground["height"][box]
    for ax in axes:
        lines = ax.contour(np.where(seen[box], height, np.nan), levels=[2000, 2600, 3200], colors=INK if ax is not axes[0] else "white", linewidths=0.6, alpha=0.7)
        ax.clabel(lines, fmt="%d m", fontsize=7)
        ax.set_xticks([]), ax.set_yticks([]), [s.set_visible(False) for s in ax.spines.values()]
    bar = fig.colorbar(shown, ax=axes, fraction=0.014, pad=0.012, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0", "half", "all"]), bar.outline.set_visible(False)
    bar.set_label("Coherence left, share of the expected", color=QUIET, fontsize=9)
    fig.savefig(OUT / "maps.png", dpi=130, bbox_inches="tight", facecolor="white")


def charts():
    pairs = list(csv.DictReader(open("results/pairs.csv")))
    days = list(csv.DictReader(open("results/days.csv")))
    calm = [p for p in pairs if p["second"] < STORM_FROM]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    x = np.array([float(p["orbit_distance_m"]) for p in calm])
    for name, colour in (("bare ground", BLUE), ("trees", ORANGE)):
        y = np.array([float(p[name]) for p in calm])
        ax.plot(x, y, "o", ms=5, color=colour, mec="white", mew=0.7, label=name.capitalize())
    ax.set(ylim=(0, 1), xlim=(-10, None), xlabel="Distance between the orbits (m)", ylabel="Coherence")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.1, fontsize=9, borderaxespad=0)
    title(ax, "Orbit distance decides", f"{len(calm)} pairs of quiet days")
    ax = axes[1]
    t = np.array([int(p["days"]) for p in calm])
    close = x <= 60
    for name, colour in (("bare ground", BLUE), ("trees", ORANGE)):
        y = np.array([float(p[name]) for p in calm])
        ax.plot(t[close], y[close], "o", ms=5, color=colour, mec="white", mew=0.7)
    ax.set(ylim=(0, 1), xlim=(0, 13), xlabel="Days between the images", ylabel="Coherence", xticks=range(1, 14, 2))
    title(ax, "Time matters less", f"{int(close.sum())} pairs with orbits less than 60 m apart")
    ax = axes[2]
    label = [int(d["day"][-2:]) for d in days]
    naive, fair = ([100 * float(d[k]) for d in days] for k in ("fixed_limit", "changed"))
    ax.plot(label, naive, color="#b5b5b5", lw=1.8, marker="o", ms=5, mec="white", mew=0.8, label="Simple rule: coherence below 0.4")
    ax.plot(label, fair, color=BLUE, lw=2.2, marker="o", ms=6, mec="white", mew=1, label="Against the expected coherence")
    ax.set(ylim=(0, 100), xlabel="Day in February 2026", ylabel="Changed ground (%)", xticks=label[::2])
    ax.legend(frameon=False, loc="upper left", fontsize=9, borderaxespad=0)
    title(ax, "Only the storm stands out", "share of ground reported as changed")
    fig.savefig(OUT / "charts.png", dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    maps()
    charts()
