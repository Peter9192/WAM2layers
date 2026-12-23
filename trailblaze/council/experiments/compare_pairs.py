"""Forward against backward for every pair of cells: python compare_pairs.py out c4_l0.5_dt480

T[j, i] is the water (kg) that evaporates in cell j and rains out in cell i, over the whole
period. Forward tagged the evaporation of j; backward tagged the rain of i.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np

folder, name = sys.argv[1:3]
n = int(round((os.path.getsize(f"{folder}/forward_{name}.f4") / 4) ** 0.5))


def table(direction):
    """[tagged cell, other cell]. Opened again for each block, so that the pages that were read don't stay in memory."""
    return np.memmap(f"{folder}/{direction}_{name}.f4", "f4", "r", shape=(n, n))


coarsen = int(name.split("_")[0][1:])
lat, lon = 60 - 0.25 * np.arange(121), -50 + 0.25 * np.arange(321)
trim = lambda x: x[: len(x) // coarsen * coarsen].reshape(-1, coarsen).mean(1)
lat, lon = trim(lat), trim(lon)
shape = lat.size, lon.size
assert n == lat.size * lon.size
la, lo = (np.deg2rad(x.ravel()) for x in np.meshgrid(lat, lon, indexing="ij"))

total = {"F": float(sum(table("forward")[k : k + 2048].sum(dtype="f8") for k in range(0, n, 2048))),
         "B": float(sum(table("backward")[k : k + 2048].sum(dtype="f8") for k in range(0, n, 2048)))}
edges = np.array([0, 100, 250, 500, 1000, 2000, 4000, 20000])
evap_f, evap_b, rain_f, rain_b, moved_j, moved_i = (np.zeros(n) for _ in range(6))
by_distance = np.zeros((2, len(edges) - 1))
size, misplaced = 1024, 0.0
for a in range(0, n, size):
    f = table("forward")[a : a + size].astype("f8")
    b = np.concatenate([table("backward")[c : c + size, a : a + size] for c in range(0, n, size)]).T.astype("f8")
    evap_f[a : a + size], evap_b[a : a + size] = f.sum(1), b.sum(1)
    rain_f += f.sum(0)
    rain_b += b.sum(0)
    d = abs(f / total["F"] - b / total["B"])
    misplaced += d.sum() / 2
    moved_j[a : a + size] = d.sum(1) / 2
    moved_i += d.sum(0) / 2
    cos = np.sin(la[a : a + size, None]) * np.sin(la) + np.cos(la[a : a + size, None]) * np.cos(la) * np.cos(lo[a : a + size, None] - lo)
    k = np.digitize(6371 * np.arccos(np.clip(cos, -1, 1)), edges) - 1
    by_distance += [np.bincount(k.ravel(), x.ravel(), len(edges) - 1) for x in (f, b)]
print(f"{name}: forward {total['F']:.4e} kg, backward {total['B']:.4e} kg: backward/forward {100 * (total['B'] / total['F'] - 1):+.2f}%")
print(f"pairs: {100 * misplaced:.2f}% of the water is with another pair (after giving both the same total)")
for k in range(len(edges) - 1):
    if by_distance[0, k]:
        print(f"  {edges[k]:5}-{edges[k + 1]:5} km: {100 * by_distance[0, k] / total['F']:5.1f}% of the water, backward/forward {100 * (by_distance[1, k] / by_distance[0, k] - 1):+6.1f}%")
for what, f, b in (("evaporation", evap_f, evap_b), ("rain", rain_f, rain_b)):
    ok = f > f.max() * 1e-3
    r = 100 * (b[ok] / f[ok] - 1)
    print(f"  per cell of {what}: backward/forward 5, 50, 95%: {np.percentile(r, 5):+.1f} {np.median(r):+.1f} {np.percentile(r, 95):+.1f}%")
np.savez(f"{folder}/summary_{name}.npz", lat=lat, lon=lon, evap_f=evap_f, evap_b=evap_b, rain_f=rain_f, rain_b=rain_b, moved_j=moved_j, moved_i=moved_i, by_distance=by_distance)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), layout="constrained", subplot_kw={"projection": ccrs.PlateCarree()})
for ax, title, f, b in ((axes[0], "by where it evaporated", evap_f, evap_b), (axes[1], "by where it rained out", rain_f, rain_b)):
    r = np.where(f > f.max() * 1e-3, 100 * (b / np.where(f > 0, f, 1) - 1), np.nan).reshape(shape)
    im = ax.pcolormesh(lon, lat, r, cmap="RdBu_r", vmin=-30, vmax=30, shading="nearest")
    ax.coastlines(lw=0.6)
    ax.set_title(title)
fig.colorbar(im, ax=axes, label="backward compared with forward (%)", extend="both")
fig.savefig(f"{folder}/directions_{name}.png", dpi=130)
