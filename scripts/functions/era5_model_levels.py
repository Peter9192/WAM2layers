# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray"]
# ///
"""Prepare ERA5 data on model levels for WAM2layers.

uv run era5_model_levels.py 2021-07-01 2021-07-14 --output wam_input
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from blocks import close_balance, write_days

LEVELS = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120]
LEVELS += [123, 125, 128, 130, 131, 132, 133, 134, 135, 136, 137]
BOUNDARY = 111  # the lowest level in the upper layer
SECONDS = 3600  # between two times


def read(files, start, end):
    """Open all files, with our names and units. This doesn't read the data yet.

    There is one file per variable per day. We also need the day before the start.
    """
    data = xr.open_mfdataset(files, chunks={"time": 1})
    first = pd.Timestamp(start) - pd.Timedelta(seconds=SECONDS)
    data = data.sel(time=slice(first, end), level=LEVELS)

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    data["precip"] = 1000 * (data.tp.clip(min=0) + data.e.clip(min=0)) / SECONDS
    data["evap"] = 1000 * -data.e.clip(max=0) / SECONDS
    return data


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


def integrate(data):
    """Return the water in two layers, and its transport with the wind, at each time."""
    water = data.q * level_thickness(data.sp) / 9.80665  # kg m-2

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in data:
        water = water * (data.tcw / water.sum("level"))

    layer = pd.Index(["lower", "upper"], name="layer")
    in_layer = xr.concat([water.level > BOUNDARY, water.level <= BOUNDARY], layer)
    levels = {"s": water, "fx": water * data.u, "fy": water * data.v}
    layers = xr.Dataset(levels).where(in_layer).sum("level")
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
        result.assign_attrs(title="ERA5 on model levels for WAM2layers"), args.output
    )
