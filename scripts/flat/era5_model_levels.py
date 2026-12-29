# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray"]
# ///
"""Prepare ERA5 data on model levels for WAM2layers.

Change the settings below, and then: uv run era5_model_levels.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

start, end = "2021-07-01", "2021-07-14T23:00"
# One file per variable per day, also of the day before the start
files = "era5/ERA5_*.nc"
output = "wam_input"
levels = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120]
levels += [123, 125, 128, 130, 131, 132, 133, 134, 135, 136, 137]
boundary = 111  # the lowest level in the upper layer
seconds = 3600  # between two times

# 1. Open all files. This doesn't read the data yet
data = xr.open_mfdataset(files, chunks={"time": 1})
first = pd.Timestamp(start) - pd.Timedelta(seconds=seconds)
data = data.sel(time=slice(first, end), level=levels)

# Rain and evaporation are totals over the hour before, in m. Evaporation is negative; positive
# values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
precip = 1000 * (data.tp.clip(min=0) + data.e.clip(min=0)) / seconds
evap = 1000 * -data.e.clip(max=0) / seconds

# 2. The pressure at the edges of a level is a + b * surface pressure. The table has a and b at
# the edges of all 137 levels. We skip some levels, so put the edges halfway those that we use
table = Path(__file__).parent / "era5_model_levels.csv"
ab = pd.read_csv(table)[["a [Pa]", "b"]].values
centre = ((ab[1:] + ab[:-1]) / 2)[np.array(levels) - 1]
edges = np.concatenate([ab[:1], (centre[1:] + centre[:-1]) / 2, ab[-1:]])
da, db = np.diff(edges, axis=0).T
thickness = (
    xr.DataArray(da, {"level": levels}) + xr.DataArray(db, {"level": levels}) * data.sp
)

# 3. Water in each level [kg m-2]. Liquid water and ice are not in the humidity. Add them in
# proportion to the water vapour
water = data.q * thickness / 9.80665
water = water * (data.tcw / water.sum("level"))

# 4. Add up the levels in each layer: the water, and how much of it moves with the wind
layer = pd.Index(["lower", "upper"], name="layer")
in_layer = xr.concat([water.level > boundary, water.level <= boundary], layer)
s = water.where(in_layer).sum("level")  # kg m-2
fx = (water * data.u).where(in_layer).sum("level")  # kg m-1 s-1
fy = (water * data.v).where(in_layer).sum("level")

# 5. How much moved between two times? The wind is known at the start and end of each interval,
# so the mean of those is an estimate of the average. The first interval has no start: NaN
fx = (fx + fx.shift(time=1)) / 2
fy = (fy + fy.shift(time=1)) / 2
change = (s - s.shift(time=1)) / seconds
s_mean = (s + s.shift(time=1)) / 2

# 6. What leaves each grid cell with the wind, minus what enters it [kg m-2 s-1]. Cells at the
# edge have a neighbour that we don't know: NaN. Latitude decreases, so the next row is south
radians = np.pi / 180
dlat = abs(float(data.latitude[1] - data.latitude[0]))
dlon = float(data.longitude[1] - data.longitude[0])
north = np.minimum(data.latitude + dlat / 2, 90) * radians
south = np.maximum(data.latitude - dlat / 2, -90) * radians
area = 6.371e6**2 * dlon * radians * (np.sin(north) - np.sin(south))  # m2
dy = 111089.56 * dlat  # m
dx = 111089.56 * dlon * (np.cos(north) + np.cos(south)) / 2
outflow_x = (fx.shift(longitude=-1) - fx.shift(longitude=1)) / 2 * dy / area
outflow_y = ((fy * dx).shift(latitude=1) - (fy * dx).shift(latitude=-1)) / 2 / area
outflow = outflow_x + outflow_y

# 7. The water balance of each layer: change = evaporation - rain - outflow + vertical flux.
# Rain comes from both layers in proportion to their water. The balance never closes completely:
# the residual is water that appears without a cause. We divide it over both layers in
# proportion to their water, and then the vertical flux follows from the lower layer
rain = precip * s_mean / s_mean.sum("layer")
unexplained = change + outflow + rain
unexplained = unexplained - evap.where(unexplained.layer == "lower", 0)
residual = unexplained.sum("layer", skipna=False)
share = s / s.sum("layer")
fz = (unexplained - share * residual).sel(layer="lower", drop=True)  # positive downward

# 8. Write a file for each day. Only now, all data is read and calculated, hour by hour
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
    attrs={"title": "ERA5 on model levels for WAM2layers", "source": "ERA5, ECMWF"},
)
result = result.sel(time=slice(start, end)).astype("float32")
result = result.transpose("time", "layer", "latitude", "longitude")
Path(output).mkdir(exist_ok=True, parents=True)
for day, hours in result.groupby(result.time.dt.strftime("%Y-%m-%d")):
    print(day)
    compress = {name: {"zlib": True} for name in hours.data_vars}
    hours.to_netcdf(f"{output}/{day}_fluxes_storages.nc", encoding=compress)
