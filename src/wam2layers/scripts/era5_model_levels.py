# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ERA5 data on model levels for WAM2layers.

uv run src/wam2layers/scripts/era5_model_levels.py 2021-07-01 2021-07-14 --output wam_input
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
LEVELS = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120]
LEVELS += [123, 125, 128, 130, 131, 132, 133, 134, 135, 136, 137]
BOUNDARY = 111  # the lowest level in the upper layer
ALL_LEVELS = list(range(1, 138))
INTERVAL = pd.Timedelta("1h")  # between two times in the data
TABLE = Path(__file__).parent / "tableERA5model_to_pressure.csv"
SOURCE = "ERA5, www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"


def read(files, day, levels):
    """Return a day and the hour before on the original levels, with our units."""
    profiles = [open_variable(files, day, name, "_ml") for name in ["q", "u", "v"]]
    surface = [open_variable(files, day, name) for name in ["sp", "tp", "e"]]
    on_levels = xr.merge(profiles + surface, join="exact").sel(
        level=levels or ALL_LEVELS
    )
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


def level_thickness(surface_pressure, levels):
    """Return the difference in pressure between the edges of each level [Pa].

    The pressure at the edges is a + b * surface pressure. The table has a and b for all 137
    on_levels. If we skip some levels, the edges are halfway those that we use.
    """
    ab = pd.read_csv(TABLE)[["a [Pa]", "b"]].values
    if len(levels) < 137:
        centre = ((ab[1:] + ab[:-1]) / 2)[np.array(levels, dtype=int) - 1]
        ab = np.concatenate([ab[:1], (centre[1:] + centre[:-1]) / 2, ab[-1:]])
    da, db = (xr.DataArray(x, {"level": levels}) for x in np.diff(ab, axis=0).T)
    return da + db * surface_pressure


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    water = (
        on_levels.q * level_thickness(on_levels.sp, on_levels.level.values) / 9.80665
    )  # kg m-2

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in on_levels:
        water = water * (on_levels.tcw / water.sum("level"))

    # Add up the levels in each layer
    moving = xr.Dataset(
        {"s": water, "fx": water * on_levels.u, "fy": water * on_levels.v}
    )
    lower = moving.sel(level=moving.level > boundary).sum("level", skipna=False)
    upper = moving.sel(level=moving.level <= boundary).sum("level", skipna=False)
    layers = xr.concat([lower, upper], pd.Index(["lower", "upper"], name="layer"))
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
    levels: list[int] = LEVELS,
    boundary: int = BOUNDARY,
):
    """Prepare all times from start up to and including end, with a file for each day.

    Args:
        start: First time, such as 2021-07-01.
        end: Last time, such as 2021-07-14 or 2021-07-14T06:00.
        files: Path of the input, with {year}, {month}, {day}, {levtype} and {variable} in it.
        output: Folder for the results.
        levels: Numbers of the levels to use.
        boundary: The lowest level in the upper layer.
    """
    for day in pd.date_range(start[:10], end[:10]):
        on_levels = read(files, day, levels)
        layers = integrate(on_levels, boundary)
        layers = average_transport(layers)
        wam_input = wamprep.close_balance(layers)

        wam_input = wam_input.sel(time=f"{day:%Y-%m-%d}").sel(time=slice(start, end))
        wam_input = wamprep.apply_conventions(
            wam_input, title="ERA5 data on model levels", source=SOURCE
        )
        wamprep.check_input(wam_input)
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, output, calendar="standard")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(main)
