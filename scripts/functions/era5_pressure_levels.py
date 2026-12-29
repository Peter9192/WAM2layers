# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray"]
# ///
"""Prepare ERA5 data on pressure levels for WAM2layers.

uv run era5_pressure_levels.py 2021-07-01 2021-07-14 --output wam_input
"""

import argparse

import numpy as np
import pandas as pd
import xarray as xr
from blocks import close_balance, points_to_layers, write_days

# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY_FACTOR, BOUNDARY_OFFSET = 0.72878581, 7438.803223
SECONDS = 3600  # between two times


def read(files, start, end):
    """Open all files, with our names and units. This doesn't read the data yet.

    There is one file per variable per day. We also need the day before the start.
    """
    data = xr.open_mfdataset(files, chunks={"time": 1})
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
    parser.add_argument("--files", default="era5/ERA5_*.nc")
    parser.add_argument("--output", default="wam_input")
    args = parser.parse_args()

    data = read(args.files, args.start, args.end)
    layers = integrate(data)
    layers = average(layers)
    result = close_balance(layers).sel(time=slice(args.start, args.end))
    write_days(
        result.assign_attrs(title="ERA5 on pressure levels for WAM2layers"), args.output
    )
