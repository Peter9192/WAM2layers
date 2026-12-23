"""Write results as the netCDF files of main: one file per output time."""

from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.reference.variables import DATA_ATTRIBUTES


def to_netcdf(results, folder, tracer=0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ds = results.to_xarray().isel(tracer=tracer, drop=True)
    kind = "backtrack" if results.direction == "backward" else "forwardtrack"
    for index, t in enumerate(ds.time.values):
        one = ds.isel(time=[index]).load()
        for name in one.data_vars:
            assert not np.isnan(one[name]).any(), f"{name} at {t} is missing"
            one[name].attrs = DATA_ATTRIBUTES.get(name, {})
            one[name].encoding = {"zlib": True, "complevel": 1}
        one.attrs = {"title": f"WAM2layers {results.direction} tracking"}
        path = folder / f"{kind}_{t.strftime('%Y-%m-%dT%H-%M')}.nc"
        partial = path.with_suffix(".partial")
        xr.Dataset(one).to_netcdf(partial, engine="netcdf4")
        partial.rename(path)
