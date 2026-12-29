# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray", "cftime"]
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

Change the settings below, and then: uv run cmip6.py
"""

from pathlib import Path

import pandas as pd
import xarray as xr
from blocks import close_balance, points_to_layers, write_days

start, end = "2010-01-01", "2010-01-31T18:00"
files = "cmip/{variable}_*.nc"
output = "wam_input"
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
boundary_factor, boundary_offset = 0.72878581, 7438.803223
seconds = 6 * 3600  # between two times

# 1. Open all files. This doesn't read the data yet. Wind, humidity and surface pressure come
# from the tables 6hrPlevPt and 6hrLev: values at one time
variables = ["ua", "va", "hus", "uas", "vas", "huss", "ps"]
paths = [path for v in variables for path in Path().glob(files.format(variable=v))]
calendar = xr.coders.CFDatetimeCoder(use_cftime=True)  # models can have their own
settings = {"chunks": {"time": 1}, "decode_times": calendar, "compat": "override"}
# Humidity can have more levels than wind: "inner" keeps those that they have in common
data = xr.open_mfdataset(paths, join="inner", **settings)

# Rain and latent heat come from the table 3hr: averages over 3 hours, with the time in the
# middle. Combine two of them, with the time at the end. Negative evaporation is dew: add it to
# the rain
paths = [path for v in ["pr", "hfls"] for path in Path().glob(files.format(variable=v))]
surface = xr.open_mfdataset(paths, **settings)[["pr", "hfls"]]
surface = surface.coarsen(time=2).mean()
surface["time"] = surface.indexes["time"] + pd.Timedelta("3h")
evaporation = surface.hfls / 2.45e6  # W m-2 to kg m-2 s-1
data["precip"] = surface.pr.clip(min=0) - evaporation.clip(max=0)
data["evap"] = evaporation.clip(min=0)

names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
names |= {"ua": "u", "va": "v", "hus": "q"}
data = data.rename(names).sortby("latitude", ascending=False)  # many are south to north
precip, evap = data.precip, data.evap

# 2. Integrate to two layers
surface = xr.Dataset({"u": data.uas, "v": data.vas, "q": data.huss, "p": data.ps})
boundary = boundary_factor * data.ps + boundary_offset
layers = points_to_layers(data[["u", "v", "q"]], surface, boundary)
s, fx, fy = layers.s, layers.fx, layers.fy

# 3. The wind is known at the start and end of each interval, so the mean of those is an
# estimate of the average. The first interval has no start: NaN
fx = (fx + fx.shift(time=1)) / 2
fy = (fy + fy.shift(time=1)) / 2

# 4. The vertical flux closes the water balance
names = {"s": s, "fx": fx, "fy": fy, "precip": precip, "evap": evap}
result = close_balance(
    xr.Dataset(names, attrs={"title": "CMIP6 for WAM2layers", "source": "CMIP6"})
)
write_days(result.sel(time=slice(start, end)), output)
