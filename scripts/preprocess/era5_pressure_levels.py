# /// script
# requires-python = ">=3.12"
# dependencies = ["netcdf4", "numpy", "pandas", "xarray"]
# ///
"""Prepare ERA5 data on pressure levels for WAM2layers.

uv run era5_pressure_levels.py 2021-07-01 2021-07-14 --output wam_input
"""

import argparse
from glob import glob

import numpy as np
import pandas as pd
import xarray as xr
from blocks import check_layers, close_balance, points_to_layers, write_day

# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY_FACTOR, BOUNDARY_OFFSET = 0.72878581, 7438.803223
SECONDS = 3600  # between two times


def read(files, day):
    """Return a day and the hour before, on the original levels, with our units.

    There is one file per variable per day. We use float32, because it takes half the memory.
    """
    times = slice(day - pd.Timedelta("1h"), day + pd.Timedelta("23h"))
    paths = glob(files.format(day=f"{day - pd.Timedelta('1D'):%Y-%m-%d}"))
    paths += glob(files.format(day=f"{day:%Y-%m-%d}"))

    variables = []
    for path in paths:
        variable = xr.open_dataset(path)
        # Files of the new Climate Data Store have extra coordinates, and other names
        variable = variable.drop_vars(["number", "expver"], errors="ignore")
        names = {"valid_time": "time", "pressure_level": "level"}
        names = {old: new for old, new in names.items() if old in variable.dims}
        variable = variable.rename(names).sel(time=times)
        variables.append(variable.astype("float32").load())
    levels = xr.combine_by_coords(variables, combine_attrs="drop")
    levels["level"] = levels.level.astype("float32") * 100  # hPa to Pa

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    levels["precip"] = 1000 * (levels.tp.clip(min=0) + levels.e.clip(min=0)) / SECONDS
    levels["evap"] = 1000 * -levels.e.clip(max=0) / SECONDS

    # The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
    celsius = levels.d2m - 273.15
    vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    levels["q_surface"] = ratio * vapour / (levels.sp - (1 - ratio) * vapour)  # kg kg-1
    return levels


def integrate(levels):
    """Return the water in two layers, and its transport with the wind, at each time."""
    surface = {"u": levels.u10, "v": levels.v10, "q": levels.q_surface, "p": levels.sp}
    boundary = BOUNDARY_FACTOR * levels.sp + BOUNDARY_OFFSET
    layers = points_to_layers(levels[["u", "v", "q"]], xr.Dataset(surface), boundary)

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in levels:
        layers = layers * (levels.tcw / layers.s.sum("layer"))
    return layers.assign(precip=levels.precip, evap=levels.evap)


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", help="first day, such as 2021-07-01")
    parser.add_argument("end", help="last day, such as 2021-07-14")
    parser.add_argument("--files", default="era5/ERA5_{day}_*.nc")
    parser.add_argument("--output", default="wam_input")
    args = parser.parse_args()

    for day in pd.date_range(args.start, args.end):
        levels = read(args.files, day)
        layers = integrate(levels)
        check_layers(layers)
        layers = average_transport(layers)
        wam_input = close_balance(layers).sel(time=f"{day:%Y-%m-%d}")
        write_day(wam_input, args.output, title="ERA5 on pressure levels")
