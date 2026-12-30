# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ERA5 data on pressure levels for WAM2layers.

uv run src/wam2layers/scripts/era5_pressure_levels.py 2021-07-01 2021-07-14 --output wam_input
"""

import logging
from pathlib import Path

import cyclopts
import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep

logger = logging.getLogger(__name__)

FILES = "era5/ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
LEVELS = None  # hPa, such as [500, 700, 850, 1000]. None uses all levels in the files
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY = (0.72878581, 7438.803223)
INTERVAL = pd.Timedelta("1h")  # between two times in the data
SOURCE = "ERA5, www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"


def read(files, day, levels):
    """Return a day and the hour before on the original levels, with our units."""
    profiles = [open_variable(files, day, name, "_pl") for name in ["q", "u", "v"]]
    names = ["sp", "d2m", "u10", "v10", "tp", "e"]
    surface = [open_variable(files, day, name) for name in names]
    selection = {"level": levels} if levels else {}
    on_levels = xr.merge(profiles + surface, join="exact").sel(selection)
    on_levels["level"] = on_levels.level.astype("float32") * 100  # hPa to Pa
    try:
        on_levels["tcw"] = open_variable(files, day, "tcw")
    except FileNotFoundError:
        logger.warning("No total column water, so we only use the water vapour")

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    seconds = INTERVAL.total_seconds()
    on_levels["precip"] = (
        1000 * (on_levels.tp.clip(min=0) + on_levels.e.clip(min=0)) / seconds
    )
    on_levels["evap"] = 1000 * -on_levels.e.clip(max=0) / seconds

    # The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
    celsius = on_levels.d2m - 273.15
    vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    on_levels["q_surface"] = (
        ratio * vapour / (on_levels.sp - (1 - ratio) * vapour)
    )  # kg kg-1
    return on_levels


def open_variable(files, day, name, levtype=""):
    """Return one variable, for a day and the hour before."""
    paths = [
        files.format(
            year=t.year, month=t.month, day=t.day, levtype=levtype, variable=name
        )
        for t in [day - INTERVAL, day]
    ]
    if not Path(paths[0]).exists():  # the very start of the data
        paths = paths[1:]

    parts = []
    for path in dict.fromkeys(paths):  # files can also have more than a day
        data = xr.open_dataarray(path)
        # Files of the new Climate Data Store have extra coordinates, and other names
        data = data.drop_vars(["number", "expver"], errors="ignore")
        names = {
            "valid_time": "time",
            "model_level": "level",
            "pressure_level": "level",
        }
        data = data.rename({old: new for old, new in names.items() if old in data.dims})
        data = data.sel(time=slice(day - INTERVAL, day + pd.Timedelta("23h")))
        parts.append(data.astype("float32").load())  # half the memory of float64
    return xr.concat(parts, "time").rename(name)


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    factor, offset = boundary
    surface = {
        "u": on_levels.u10,
        "v": on_levels.v10,
        "q": on_levels.q_surface,
        "p": on_levels.sp,
    }
    layers = wamprep.points_to_layers(
        on_levels[["u", "v", "q"]], xr.Dataset(surface), factor * on_levels.sp + offset
    )

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in on_levels:
        layers = layers * (on_levels.tcw / layers.s.sum("layer"))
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
        start: First time, such as 2021-07-01.
        end: Last time, such as 2021-07-14 or 2021-07-14T06:00.
        files: Path of the input, with {year}, {month}, {day}, {levtype} and {variable} in it.
        output: Folder for the results.
        levels: Pressures to use [hPa]. By default, all in the files.
        boundary: The boundary between the layers is at this factor times the surface
            pressure, plus this offset [Pa].
    """
    for day in pd.date_range(start[:10], end[:10]):
        on_levels = read(files, day, levels)
        layers = integrate(on_levels, boundary)
        layers = average_transport(layers)
        wam_input = wamprep.close_balance(layers)

        wam_input = wam_input.sel(time=f"{day:%Y-%m-%d}").sel(time=slice(start, end))
        wam_input = wamprep.apply_conventions(
            wam_input, title="ERA5 data on pressure levels", source=SOURCE
        )
        wamprep.check_input(wam_input)
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, output, calendar="standard")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(main)
