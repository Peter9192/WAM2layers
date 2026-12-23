"""Worst difference over all output files: compare_outputs.py <folder of main> <folder>"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

reference, mine = map(Path, sys.argv[1:3])
worst = {}
files = sorted(reference.glob("*track_*.nc"))
assert files, "no reference files"
for path in files:
    with xr.open_dataset(path) as a, xr.open_dataset(mine / path.name) as b:
        for name in b.data_vars:
            x, y = (np.squeeze(ds[name].values).astype("f8") for ds in (a, b))
            top = np.abs(x).max()
            diff = np.abs(x - y).max() / top if top else np.abs(y).max()
            worst[name] = max(worst.get(name, (0, "-")), (diff, path.stem[-16:]))
print(f"{len(files)} files; largest difference / largest value")
for name, (diff, when) in worst.items():
    print(f"  {name:24}{diff:9.1e}  at {when}")
