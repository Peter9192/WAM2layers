# /// script
# requires-python = ">=3.12"
# dependencies = ["dask", "netcdf4", "numpy", "pandas", "xarray", "cftime"]
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

uv run cmip6.py 2010-01-01 2010-01-31 --output wam_input
"""

import argparse
from glob import glob

import pandas as pd
import xarray as xr
from blocks import close_balance, points_to_layers, write_days

# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY_FACTOR, BOUNDARY_OFFSET = 0.72878581, 7438.803223
LATENT_HEAT = 2.45e6  # J kg-1


def open_variables(names, files):
    """Open all files with these variables. This doesn't read the data yet."""
    paths = [path for name in names for path in glob(files.format(variable=name))]
    calendar = xr.coders.CFDatetimeCoder(use_cftime=True)  # models can have their own
    # Humidity can have more levels than wind: "inner" keeps those that they have in common
    settings = {"join": "inner", "compat": "override", "decode_times": calendar}
    return xr.open_mfdataset(paths, chunks={"time": 1}, **settings)


def read(files):
    """Return all variables, with our names and units."""
    # Values at one time, from the tables 6hrPlevPt and 6hrLev
    data = open_variables(["ua", "va", "hus", "uas", "vas", "huss", "ps"], files)

    # Averages over 3 hours from the table 3hr, with the time in the middle. Combine two of
    # them, with the time at the end
    surface = open_variables(["pr", "hfls"], files)[["pr", "hfls"]]
    surface = surface.coarsen(time=2).mean()
    surface["time"] = surface.indexes["time"] + pd.Timedelta("3h")

    # Negative evaporation is dew: add it to the rain
    evaporation = surface.hfls / LATENT_HEAT  # W m-2 to kg m-2 s-1
    data["precip"] = surface.pr.clip(min=0) - evaporation.clip(max=0)
    data["evap"] = evaporation.clip(min=0)

    names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
    data = data.rename(names | {"ua": "u", "va": "v", "hus": "q"})
    return data.sortby("latitude", ascending=False)  # many are south to north


def integrate(data):
    """Return the water in two layers, and its transport with the wind, at each time."""
    surface = {"u": data.uas, "v": data.vas, "q": data.huss, "p": data.ps}
    boundary = BOUNDARY_FACTOR * data.ps + BOUNDARY_OFFSET
    layers = points_to_layers(data[["u", "v", "q"]], xr.Dataset(surface), boundary)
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
    parser.add_argument("--files", default="cmip/{variable}_*.nc")
    parser.add_argument("--output", default="wam_input")
    args = parser.parse_args()

    data = read(args.files)
    layers = integrate(data)
    layers = average(layers)
    result = close_balance(layers).sel(time=slice(args.start, args.end))
    write_days(result.assign_attrs(title="CMIP6 for WAM2layers"), args.output)
