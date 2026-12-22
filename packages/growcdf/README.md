# growcdf

Append xarray datasets to a netCDF file, along an unlimited dimension.

xarray can append to a Zarr store, but not to a netCDF file
([open since 2017](https://github.com/pydata/xarray/issues/1672)). So simulations and scripts that
run every day end up with thousands of small files, or with everything in memory.

```python
import numpy as np, pandas as pd, xarray as xr
import growcdf

for day in pd.date_range("2024-06-01", periods=3):
    ds = xr.Dataset({"rain": (("time", "station"), np.random.rand(1, 4))}, {"time": [day]})
    growcdf.append(ds, "rain.nc")

print(xr.open_dataset("rain.nc").sizes)
```

Use `with growcdf.Writer(path) as output: output.append(ds)` to write many times to one file.

It is easy to write the wrong numbers when you do this yourself: a file has units, a calendar and
packing of its own. For example, the snippet that many people copy from the xarray issue stores
06:00 as 00:00 if the times in the file are whole days, and says nothing. `growcdf` refuses what
doesn't fit, before it changes the file:

- times or values that the file can't represent;
- another grid, other variables, or another order of the dimensions;
- steps that are in the file already, or that come before the end. With `existing="skip"` or
  `existing="replace"` you can start a job again that stopped halfway.

`growcdf` uses the locks of xarray, so other threads can read netCDF files while it writes. This
needs a recent version: it works with xarray 2026.12 and netCDF4 1.7.6, but with older versions
that we tried, xarray crashes when it is used in two threads, also without `growcdf`.

`examples/iron_rod.py` is a
simulation that stops and continues.

**Use something else** if you can choose the file format: `Dataset.to_zarr(append_dim="time")` can
write in parallel, and works with dask. `growcdf` is for one process, loads each piece in memory,
doesn't know netCDF groups, and doesn't change the attributes of a file that exists.
