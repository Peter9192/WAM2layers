# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray", "gcsfs", "zarr"]
# ///
"""Prepare ARCO-ERA5 for WAM2layers: ERA5 in the cloud, on 37 pressure levels.

Change the settings below, and then: uv run arco_era5.py
"""

import numpy as np
import pandas as pd
import xarray as xr
from blocks import close_balance, points_to_layers, write_days

start, end = "2021-07-01", "2021-07-14T23:00"
url = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
output = "wam_input"
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
boundary_factor, boundary_offset = 0.72878581, 7438.803223
seconds = 3600  # between two times

# 1. Open the data. This doesn't read it yet
names = {
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "specific_humidity": "q",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_pressure": "sp",
    "2m_dewpoint_temperature": "d2m",
    "total_column_water": "tcw",
    "total_precipitation": "tp",
    "evaporation": "e",
}
data = xr.open_zarr(url, chunks={"time": 1}, storage_options={"token": "anon"})
data = data[list(names)].rename(names)
first = pd.Timestamp(start) - pd.Timedelta(seconds=seconds)
data = data.sel(time=slice(first, end))
data["level"] = data.level * 100.0  # hPa to Pa
data = data.chunk(latitude=91)  # the whole world at once takes too much memory

# Rain and evaporation are totals over the hour before, in m. Evaporation is negative; positive
# values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
precip = 1000 * (data.tp.clip(min=0) + data.e.clip(min=0)) / seconds
evap = 1000 * -data.e.clip(max=0) / seconds

# The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS model
vapour = 611.21 * np.exp(17.502 * (data.d2m - 273.15) / (data.d2m - 32.19))  # Pa
ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
humidity = ratio * vapour / (data.sp - (1 - ratio) * vapour)  # kg kg-1

# 2. Integrate to two layers
surface = xr.Dataset({"u": data.u10, "v": data.v10, "q": humidity, "p": data.sp})
boundary = boundary_factor * data.sp + boundary_offset
layers = points_to_layers(data[["u", "v", "q"]], surface, boundary)

# Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
layers = layers * (data.tcw / layers.s.sum("layer"))
s, fx, fy = layers.s, layers.fx, layers.fy

# 3. The wind is known at the start and end of each interval, so the mean of those is an
# estimate of the average. The first interval has no start: NaN
fx = (fx + fx.shift(time=1)) / 2
fy = (fy + fy.shift(time=1)) / 2

# 4. The vertical flux closes the water balance
names = {"s": s, "fx": fx, "fy": fy, "precip": precip, "evap": evap}
result = close_balance(
    xr.Dataset(
        names,
        attrs={
            "title": "ARCO-ERA5 for WAM2layers",
            "source": "ARCO-ERA5, Google and ECMWF",
        },
    )
)
write_days(result.sel(time=slice(start, end)), output)
