# /// script
# requires-python = ">=3.12"
# dependencies = ["netcdf4", "numpy", "pandas", "xarray", "cftime"]
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

uv run cmip6.py 2010-01-01 2010-01-31 --output wam_input
"""

import argparse
from glob import glob

import pandas as pd
import xarray as xr
from blocks import check_layers, close_balance, points_to_layers, write_day

# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY_FACTOR, BOUNDARY_OFFSET = 0.72878581, 7438.803223
LATENT_HEAT = 2.45e6  # J kg-1
CALENDAR = xr.coders.CFDatetimeCoder(use_cftime=True)  # models can have their own


def open_variable(name, files, times):
    """Return a variable at some times, that can be in more files with a period each."""
    parts = []
    for path in sorted(glob(files.format(variable=name))):
        part = xr.open_dataset(path, decode_times=CALENDAR)[name].sel(time=times)
        if part.time.size > 0:
            parts.append(part)
    return xr.concat(parts, "time").drop_vars("height", errors="ignore").load()


def read(files, day):
    """Return a day and the 6 hours before, on the original levels, with our units."""
    # Values at one time, from the tables 6hrPlevPt and 6hrLev
    hours = pd.Timedelta("6h")
    times = slice(day - hours, day + 3 * hours)
    names = ["ua", "va", "hus", "uas", "vas", "huss", "ps"]
    variables = [open_variable(name, files, times) for name in names]
    # Humidity can have more levels than wind: "inner" keeps those that they have in common
    levels = xr.merge(variables, join="inner", combine_attrs="drop")

    # Averages over 3 hours from the table 3hr, with the time in the middle. Combine two of
    # them, with the time at the end
    times = slice(day - 2 * hours, day + 3 * hours)
    variables = [open_variable(name, files, times) for name in ["pr", "hfls"]]
    surface = xr.merge(variables, join="exact", combine_attrs="drop")
    surface = surface.coarsen(time=2).mean()
    surface["time"] = surface.indexes["time"] + pd.Timedelta("3h")

    # Negative evaporation is dew: add it to the rain
    evaporation = surface.hfls / LATENT_HEAT  # W m-2 to kg m-2 s-1
    levels["precip"] = surface.pr.clip(min=0) - evaporation.clip(max=0)
    levels["evap"] = evaporation.clip(min=0)

    names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
    levels = levels.rename(names | {"ua": "u", "va": "v", "hus": "q"})
    return levels.sortby("latitude", ascending=False)  # many are south to north


def integrate(levels):
    """Return the water in two layers, and its transport with the wind, at each time."""
    surface = {"u": levels.uas, "v": levels.vas, "q": levels.huss, "p": levels.ps}
    boundary = BOUNDARY_FACTOR * levels.ps + BOUNDARY_OFFSET
    layers = points_to_layers(levels[["u", "v", "q"]], xr.Dataset(surface), boundary)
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
    parser.add_argument("start", help="first day, such as 2010-01-01")
    parser.add_argument("end", help="last day, such as 2010-01-31")
    parser.add_argument("--files", default="cmip/{variable}_*.nc")
    parser.add_argument("--output", default="wam_input")
    args = parser.parse_args()

    file = glob(args.files.format(variable="ua"))[0]
    calendar = xr.open_dataset(file, decode_times=CALENDAR).time.dt.calendar
    settings = {"calendar": calendar, "use_cftime": True}
    for day in xr.date_range(args.start, args.end, freq="D", **settings):
        levels = read(args.files, day)
        layers = integrate(levels)
        check_layers(layers)
        layers = average_transport(layers)
        wam_input = close_balance(layers).sel(time=f"{day:%Y-%m-%d}")
        write_day(wam_input, args.output, title="CMIP6")
