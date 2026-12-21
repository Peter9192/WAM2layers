"""Count negative and near-zero specific humidity per model level in ERA5 files."""

import sys

import xarray as xr

q = xr.open_mfdataset(sys.argv[1:], combine="by_coords").q.load()
lev = next(
    d for d in q.dims if d not in ("time", "valid_time", "latitude", "longitude")
)
n = q.isel({lev: 0}).size
neg = (q < 0).sum([d for d in q.dims if d != lev]) / n
tiny = (q < 1e-6).sum([d for d in q.dims if d != lev]) / n
mass_neg = q.where(q < 0, 0).sum([d for d in q.dims if d != lev])
mass_all = abs(q).sum([d for d in q.dims if d != lev])
print(f"{lev:>6} {'q<0':>8} {'q<1e-6':>8} {'neg/|q|':>8} {'min':>10}")
for level in q[lev].values:
    print(
        f"{level:6.0f} {float(neg.sel({lev: level})):8.2%} {float(tiny.sel({lev: level})):8.2%} "
        f"{float(-mass_neg.sel({lev: level}) / mass_all.sel({lev: level})):8.2%} {float(q.sel({lev: level}).min()):10.2e}"
    )
print("total negative fraction of cells:", float((q < 0).mean()))
