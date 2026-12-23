"""Characterise near-dry cells: q below 1% of the median of its 8 neighbours.

Per model level: how many, how many are isolated (no such neighbour), the surface
pressure there (orography), and how long a spot lasts at the same place.
"""

import sys

import numpy as np
import xarray as xr
from scipy import ndimage

folder = sys.argv[1]
days = sys.argv[2].split(",")
q = xr.open_mfdataset([f"{folder}/ERA5_2021-07-{d}_ml_q.nc" for d in days]).q.load()
ps = xr.open_mfdataset([f"{folder}/ERA5_2021-07-{d}_sp.nc" for d in days]).sp.load()
lev = "level" if "level" in q.dims else next(d for d in q.dims if "lev" in d)
tdim = next(d for d in q.dims if "time" in d)
foot = np.ones((3, 3), bool)
foot[1, 1] = False
print(
    f"{'level':>5} {'dry':>7} {'isolated':>8} {'ps<900':>7} {'ps all<900':>10} {'median life (h)':>15} {'q median':>9}"
)
mountain_all = float((ps < 90000).mean())
for level in q[lev].values:
    ql = q.sel({lev: level}).values  # time, lat, lon
    dry = np.zeros(ql.shape, bool)
    for t in range(ql.shape[0]):
        neigh = ndimage.generic_filter(ql[t], np.median, footprint=foot, mode="nearest")
        dry[t] = ql[t] < 0.01 * neigh
    n = dry.sum()
    if n == 0:
        continue
    count = np.stack(
        [
            ndimage.convolve(d.astype(int), foot.astype(int), mode="constant")
            for d in dry
        ]
    )
    isolated = (dry & (count == 0)).sum() / n
    mountain = (ps.values[dry] < 90000).mean()
    # life: consecutive hours that a cell stays dry
    runs = []
    for i, j in zip(*np.nonzero(dry.any(axis=0))):
        series = dry[:, i, j].astype(int)
        edges = np.diff(np.concatenate([[0], series, [0]]))
        runs += list(np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0])
    print(
        f"{level:5.0f} {n:7d} {isolated:8.0%} {mountain:7.0%} {mountain_all:10.0%} {np.median(runs):15.0f} {np.median(ql[dry]):9.1e}"
    )
