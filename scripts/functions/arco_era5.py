# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray", "gcsfs", "zarr"]
# ///
"""Prepare ARCO-ERA5 for WAM2layers: ERA5 in the cloud, on 37 pressure levels.

uv run arco_era5.py 2021-07-01 2021-07-14 --output wam_input
"""

import argparse

import numpy as np
import pandas as pd
import xarray as xr
from blocks import close_balance, points_to_layers, write_days

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
NAMES = {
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
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY_FACTOR, BOUNDARY_OFFSET = 0.72878581, 7438.803223
SECONDS = 3600  # between two times


def read(url, start, end):
    """Open the data, with our names and units. This doesn't read it yet."""
    data = xr.open_zarr(url, chunks={"time": 1}, storage_options={"token": "anon"})
    data = data[list(NAMES)].rename(NAMES)
    first = pd.Timestamp(start) - pd.Timedelta(seconds=SECONDS)
    data = data.sel(time=slice(first, end))
    data["level"] = data.level * 100.0  # hPa to Pa

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    data["precip"] = 1000 * (data.tp.clip(min=0) + data.e.clip(min=0)) / SECONDS
    data["evap"] = 1000 * -data.e.clip(max=0) / SECONDS

    # The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
    vapour = 611.21 * np.exp(17.502 * (data.d2m - 273.15) / (data.d2m - 32.19))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    data["q_surface"] = ratio * vapour / (data.sp - (1 - ratio) * vapour)  # kg kg-1
    return data


def integrate(data):
    """Return the water in two layers, and its transport with the wind, at each time."""
    surface = {"u": data.u10, "v": data.v10, "q": data.q_surface, "p": data.sp}
    boundary = BOUNDARY_FACTOR * data.sp + BOUNDARY_OFFSET
    layers = points_to_layers(data[["u", "v", "q"]], xr.Dataset(surface), boundary)

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in data:
        layers = layers * (data.tcw / layers.s.sum("layer"))
    return layers.assign(precip=data.precip, evap=data.evap)


def average(layers):
    """Return the average transport between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first interval has no start: NaN.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", help="first time, such as 2021-07-01")
    parser.add_argument("end", help="last time, such as 2021-07-14 or 2021-07-14T06:00")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--output", default="wam_input")
    args = parser.parse_args()

    data = read(args.url, args.start, args.end)
    layers = integrate(data)
    layers = average(layers)
    result = close_balance(layers).sel(time=slice(args.start, args.end))
    write_days(result.assign_attrs(title="ARCO-ERA5 for WAM2layers"), args.output)
