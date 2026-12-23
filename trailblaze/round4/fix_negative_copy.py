"""Diagnosis only: copy preprocessed files, moving negative s to the layer below.

Keeps the column total. Fluxes are left as they are.
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for f in sorted(src.glob("*_fluxes_storages.nc")):
    ds = xr.load_dataset(f)
    s = ds.s.values  # time, layer (bottom up), lat, lon
    moved = 0.0
    for k in range(s.shape[1] - 1, 0, -1):  # from the top down
        deficit = np.minimum(s[:, k] - 1e-6, 0)
        s[:, k] -= deficit
        s[:, k - 1] += deficit
        moved += -deficit.sum()
    assert (s > 0).all(), "bottom layer went negative"
    ds["s"].values = s
    ds.to_netcdf(dst / f.name)
    print(f.name, f"moved {moved:.2f} kg/m2 summed over cells")
