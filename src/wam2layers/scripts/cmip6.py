# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

uv run src/wam2layers/scripts/cmip6.py 2010-01-01 2010-01-31 --output wam_input

It needs these variables, for one model, experiment and member:

- 6hrPlevPt: hus, ua and va on pressure levels, and huss, uas and vas near the surface
- 6hrLev: ps
- 3hr: pr and hfls

Tested with MPI-ESM1-2-LR, historical, r1i1p1f1, on its own grid (gn), for 1 to 5 January 2010.
That is a Gaussian grid: the steps in latitude differ by less than 1%, so we don't regrid.
This model has humidity on 28 levels and wind on 7, so we use those 7. Other models should
work if they have the same variables on a regular grid, but we didn't try any.
"""

import logging
from glob import glob
from pathlib import Path

import cyclopts
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep

FILES = "cmip/{variable}_*.nc"
LEVELS = None  # Pa. None uses all levels that humidity and wind have in common
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY = (0.72878581, 7438.803223)
INTERVAL = pd.Timedelta("6h")  # between two times in the data
LATENT_HEAT = 2.45e6  # J kg-1
CALENDAR = xr.coders.CFDatetimeCoder(use_cftime=True)  # models can have their own
SOURCE = "CMIP6, {institution_id} {source_id}, {experiment_id}, {variant_label}"


def open_variable(name, files, times):
    """Return a variable at some times, that can be in more files with a period each."""
    parts = []
    for path in sorted(glob(files.format(variable=name))):
        part = xr.open_dataset(path, decode_times=CALENDAR)[name].sel(time=times)
        if part.time.size > 0:
            parts.append(part)
    return xr.concat(parts, "time").drop_vars("height", errors="ignore").load()


def read(files, day, levels):
    """Return a day and the 6 hours before, on the original levels, with our units."""
    # Values at one time, from the tables 6hrPlevPt and 6hrLev
    times = slice(day - INTERVAL, day + 3 * INTERVAL)
    names = ["ua", "va", "hus", "uas", "vas", "huss", "ps"]
    variables = [open_variable(name, files, times) for name in names]
    # Humidity can have more levels than wind: "inner" keeps those that they have in common
    on_levels = xr.merge(variables, join="inner", combine_attrs="drop")
    if levels:
        on_levels = on_levels.sel(plev=levels)

    # Averages over 3 hours from the table 3hr, with the time in the middle. Combine two of
    # them, with the time at the end
    times = slice(day - 2 * INTERVAL, day + 3 * INTERVAL)
    variables = [open_variable(name, files, times) for name in ["pr", "hfls"]]
    surface = xr.merge(variables, join="exact", combine_attrs="drop")
    surface = surface.coarsen(time=2).mean()
    surface["time"] = surface.indexes["time"] + pd.Timedelta("3h")

    # Negative evaporation is dew: add it to the rain
    evaporation = surface.hfls / LATENT_HEAT  # W m-2 to kg m-2 s-1
    on_levels["precip"] = surface.pr.clip(min=0) - evaporation.clip(max=0)
    on_levels["evap"] = evaporation.clip(min=0)

    names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
    on_levels = on_levels.rename(names | {"ua": "u", "va": "v", "hus": "q"})
    return on_levels.sortby("latitude", ascending=False)  # many are south to north


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    factor, offset = boundary
    surface = {
        "u": on_levels.uas,
        "v": on_levels.vas,
        "q": on_levels.huss,
        "p": on_levels.ps,
    }
    layers = wamprep.points_to_layers(
        on_levels[["u", "v", "q"]], xr.Dataset(surface), factor * on_levels.ps + offset
    )

    return layers.assign(precip=on_levels.precip, evap=on_levels.evap)


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def main(
    start: str,
    end: str,
    *,
    files: str = FILES,
    output: str | Path = "wam_input",
    levels: list[int] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
):
    """Prepare all times from start up to and including end, with a file for each day.

    Args:
        start: First time, such as 2010-01-01.
        end: Last time, such as 2010-01-14 or 2010-01-14T06:00.
        files: Path of the input, with {variable} in it.
        output: Folder for the results.
        levels: Pressures to use [Pa]. By default, all that humidity and wind have in common.
        boundary: The boundary between the layers is at this factor times the surface
            pressure, plus this offset [Pa].
    """
    file = glob(files.format(variable="ua"))[0]
    example = xr.open_dataset(file, decode_times=CALENDAR)
    source = SOURCE.format(**example.attrs)  # all CMIP6 files say where they come from
    calendar = example.time.dt.calendar
    settings = {"freq": "D", "calendar": calendar, "use_cftime": True}
    for day in xr.date_range(start[:10], end[:10], **settings):
        on_levels = read(files, day, levels)
        layers = integrate(on_levels, boundary)
        layers = average_transport(layers)
        wam_input = wamprep.close_balance(layers)

        wam_input = wam_input.sel(time=f"{day:%Y-%m-%d}").sel(time=slice(start, end))
        wam_input = wamprep.apply_conventions(
            wam_input, title="CMIP6 data", source=source
        )
        wamprep.check_input(wam_input)
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(main)
