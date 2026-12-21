"""Layer boundaries (fractions of surface pressure) that split the mean moisture evenly.

Mean over the Eiffel domain and two weeks: moisture per model level against the mean
p / ps at the middle of the level; the boundaries are where the cumulative moisture
from the surface reaches k / n.
"""

import sys

import numpy as np
import xarray as xr

from wam2layers.preprocessing.era5 import get_edges

folder, levels = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
q = xr.open_mfdataset(f"{folder}/ERA5_2021-07-*_ml_q.nc").q
ps = xr.open_mfdataset(f"{folder}/ERA5_2021-07-*_sp.nc").sp
a, b = get_edges(levels)
pe = (
    a[:, None, None, None] + b[:, None, None, None] * ps.values[None]
)  # edges, top down
dp = np.diff(pe, axis=0)
qv = q.transpose("level", ...).values if "level" in q.dims else q.values.swapaxes(0, 1)
moisture = (np.maximum(qv, 0) * dp).mean(axis=(1, 2, 3))  # per level, top down
frac_edges = (pe / ps.values[None]).mean(axis=(1, 2, 3))  # p / ps at the edges
# cumulative from the surface up, at the edges (bottom edge = 1)
cum = np.concatenate([[0], np.cumsum(moisture[::-1])]) / moisture.sum()
p_up = frac_edges[::-1]
for n in (3, 5, 10):
    bounds = np.interp(np.arange(1, n) / n, cum, p_up)
    print(n, "[" + ", ".join(f"{x:.3f}" for x in bounds) + "]")
