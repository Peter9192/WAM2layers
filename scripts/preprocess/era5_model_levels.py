# /// script
# requires-python = ">=3.12"
# dependencies = ["netcdf4", "numpy", "pandas", "xarray"]
# ///
"""Prepare ERA5 data on model levels for WAM2layers.

uv run era5_model_levels.py 2021-07-01 2021-07-14 --output wam_input
"""

import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from blocks import check_layers, close_balance, write_day

LEVELS = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120]
LEVELS += [123, 125, 128, 130, 131, 132, 133, 134, 135, 136, 137]
BOUNDARY = 111  # the lowest level in the upper layer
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
        names = {"valid_time": "time", "model_level": "level"}
        names = {old: new for old, new in names.items() if old in variable.dims}
        variable = variable.rename(names).sel(time=times)
        variables.append(variable.astype("float32").load())
    levels = xr.combine_by_coords(variables, combine_attrs="drop")
    levels = levels.sel(level=LEVELS)

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    levels["precip"] = 1000 * (levels.tp.clip(min=0) + levels.e.clip(min=0)) / SECONDS
    levels["evap"] = 1000 * -levels.e.clip(max=0) / SECONDS
    return levels


def level_thickness(surface_pressure):
    """Return the difference in pressure between the edges of each level [Pa].

    The pressure at the edges is a + b * surface pressure. The table has a and b for all 137
    levels. We skip some levels, so put the edges halfway those that we use.
    """
    table = Path(__file__).parent / "era5_model_levels.csv"
    ab = pd.read_csv(table)[["a [Pa]", "b"]].values
    centre = ((ab[1:] + ab[:-1]) / 2)[np.array(LEVELS) - 1]
    edges = np.concatenate([ab[:1], (centre[1:] + centre[:-1]) / 2, ab[-1:]])
    da, db = (xr.DataArray(x, {"level": LEVELS}) for x in np.diff(edges, axis=0).T)
    return da + db * surface_pressure


def integrate(levels):
    """Return the water in two layers, and its transport with the wind, at each time."""
    water = levels.q * level_thickness(levels.sp) / 9.80665  # kg m-2

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in levels:
        water = water * (levels.tcw / water.sum("level"))

    # Add up the levels in each layer
    moving = xr.Dataset({"s": water, "fx": water * levels.u, "fy": water * levels.v})
    lower = moving.sel(level=moving.level > BOUNDARY).sum("level")
    upper = moving.sel(level=moving.level <= BOUNDARY).sum("level")
    layers = xr.concat([lower, upper], pd.Index(["lower", "upper"], name="layer"))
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
        write_day(wam_input, args.output, title="ERA5 on model levels")
