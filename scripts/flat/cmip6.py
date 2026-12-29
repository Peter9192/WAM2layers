# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray", "cftime"]
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

Change the settings below, and then: uv run cmip6.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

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

# 2. Pressure levels are points. Add the top of the atmosphere (no water, same wind as the
# highest level) and the surface. Levels below the surface get the values at the surface, so
# they have no thickness
data = data.sortby("level")  # from the top down
top = data[["u", "v", "q"]].isel(level=0, drop=True)
top["q"] = 0 * top.q
surface = xr.Dataset({"u": data.uas, "v": data.vas, "q": data.huss})
above = data.level < data.ps
points = data[["u", "v", "q"]].where(above, surface)
points["p"] = data.level.where(above, data.ps)
top["p"], surface["p"] = 0 * data.ps, data.ps
points = xr.concat([top, points.drop_vars("level"), surface], "level").chunk(level=-1)

# Between two points, all values are a straight line. Each layer has a part of that line
upper, lower = points.isel(level=slice(None, -1)), points.isel(level=slice(1, None))
boundary = boundary_factor * data.ps + boundary_offset
layers = []
for bottom, ceiling in [(data.ps, boundary), (boundary, 0)]:  # the lower layer first
    p0, p1 = upper.p.clip(ceiling, bottom), lower.p.clip(ceiling, bottom)
    position = ((p0 + p1) / 2 - upper.p) / (lower.p - upper.p)  # of the middle: 0 to 1
    middle = upper + (lower - upper) * position
    water = middle.q * (p1 - p0) / 9.80665  # kg m-2
    moving = {"s": water, "fx": water * middle.u, "fy": water * middle.v}
    layers.append(xr.Dataset(moving).sum("level"))
layers = xr.concat(layers, pd.Index(["lower", "upper"], name="layer"))

s, fx, fy = layers.s, layers.fx, layers.fy

# 3. How much moved between two times? The wind is known at the start and end of each interval,
# so the mean of those is an estimate of the average. The first interval has no start: NaN
fx = (fx + fx.shift(time=1)) / 2
fy = (fy + fy.shift(time=1)) / 2
change = (s - s.shift(time=1)) / seconds
s_mean = (s + s.shift(time=1)) / 2

# 4. What leaves each grid cell with the wind, minus what enters it [kg m-2 s-1]. Cells at the
# edge have a neighbour that we don't know: NaN. Latitude decreases, so the next row is south
radians = np.pi / 180
dlat = abs(float(data.latitude[1] - data.latitude[0]))
dlon = float(data.longitude[1] - data.longitude[0])
north = np.minimum(data.latitude + dlat / 2, 90) * radians
south = np.maximum(data.latitude - dlat / 2, -90) * radians
area = 6.371e6**2 * dlon * radians * (np.sin(north) - np.sin(south))  # m2
dy = 111089.56 * dlat  # m
dx = 111089.56 * dlon * (np.cos(north) + np.cos(south)) / 2
# The first and last column are neighbours, because this is the whole world
outflow_x = (fx.roll(longitude=-1) - fx.roll(longitude=1)) / 2 * dy / area
outflow_y = ((fy * dx).shift(latitude=1) - (fy * dx).shift(latitude=-1)) / 2 / area
outflow = outflow_x + outflow_y

# 5. The water balance of each layer: change = evaporation - rain - outflow + vertical flux.
# Rain comes from both layers in proportion to their water. The balance never closes completely:
# the residual is water that appears without a cause. We divide it over both layers in
# proportion to their water, and then the vertical flux follows from the lower layer
rain = precip * s_mean / s_mean.sum("layer")
unexplained = change + outflow + rain
unexplained = unexplained - evap.where(unexplained.layer == "lower", 0)
residual = unexplained.sum("layer", skipna=False)
share = s / s.sum("layer")
fz = (unexplained - share * residual).sel(layer="lower", drop=True)  # positive downward

# 6. Write a file for each day. Only now, all data is read and calculated, hour by hour
result = xr.Dataset(
    {
        "s": s.assign_attrs(units="kg m-2", long_name="water in each layer"),
        "fx": fx.assign_attrs(units="kg m-1 s-1", long_name="eastward transport"),
        "fy": fy.assign_attrs(units="kg m-1 s-1", long_name="northward transport"),
        "fz": fz.assign_attrs(units="kg m-2 s-1", long_name="downward transport"),
        "precip": precip.assign_attrs(units="kg m-2 s-1", long_name="precipitation"),
        "evap": evap.assign_attrs(units="kg m-2 s-1", long_name="evaporation"),
        "residual": residual.assign_attrs(units="kg m-2 s-1", long_name="residual"),
    },
    attrs={"title": "CMIP6 for WAM2layers", "source": "CMIP6"},
)
result = result.sel(time=slice(start, end)).astype("float32")
result = result.transpose("time", "layer", "latitude", "longitude")
longitude = (
    result.longitude + 180
) % 360 - 180  # from -180 to 180, instead of 0 to 360
result = result.assign_coords(longitude=longitude).sortby("longitude")
Path(output).mkdir(exist_ok=True, parents=True)
for day, hours in result.groupby(result.time.dt.strftime("%Y-%m-%d")):
    print(day)
    compress = {name: {"zlib": True} for name in hours.data_vars}
    hours.to_netcdf(f"{output}/{day}_fluxes_storages.nc", encoding=compress)
