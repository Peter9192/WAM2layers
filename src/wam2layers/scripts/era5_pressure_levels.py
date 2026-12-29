# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ERA5 data on pressure levels for WAM2layers.

    uv run era5_pressure_levels.py 2021-07-01 2021-07-15 --output wam_input

What we need to know about ERA5:

- Wind, humidity and surface pressure are values at one time. The transport is an average
  over an hour, and we estimate it with the mean of the values at the start and end.
- Rain and evaporation are totals over the hour before their time, in m. So they only need
  another unit. Evaporation is negative; positive values are dew, which we add to the rain.
- Pressure levels are points, also below the surface. So we add the values at the surface
  and interpolate. ERA5 has the dew point there instead of the humidity.
- The total column water also has liquid water and ice, that are not in the humidity.

To use other levels or another boundary between the layers, change the settings below.
"""

from functools import lru_cache

import pandas as pd
import xarray as xr

import wam2layers.preprocessing as prep
from wam2layers.utils.calendar import CfDateTime

FILES = prep.era5.FILES
LEVELS = (100, 200, 300, 400, 500, 550, 600, 650, 700, 750)  # hPa. None uses all levels
LEVELS += (775, 800, 825, 850, 875, 900, 925, 950, 975, 1000)
# The pressure at the boundary between the layers is a factor times the surface pressure, plus
# an offset [Pa]. This follows the same level of the IFS model as in the script for model levels
BOUNDARY = (0.72878581, 7438.803223)
TITLE = "ERA5 data preprocessed for use in WAM2layers"
SOURCE = (
    "ECMWF Reanalysis v5 (ERA5), www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"
)


def download(start: str, end: str, files: str = FILES) -> None:
    """Download the data that `read` needs, from the day before start until end."""
    # TODO: get the data from the Climate Data Store. Skip files that are already there
    raise NotImplementedError("Use scripts/download_era5_pl.py in our repository.")


def prepare(
    time: CfDateTime,
    files: str = FILES,
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
) -> xr.Dataset:
    """Return everything that the tracking needs for the interval that ends at this time."""
    interval = pd.Timedelta(frequency)
    after = make_layers(time, files, levels, boundary, frequency)
    try:
        before = make_layers(time - interval, files, levels, boundary, frequency)
    except (FileNotFoundError, KeyError):  # the very start of the data
        before = prep.unknown(after, time)

    # Values at one time, so the mean of the start and end is an estimate of the average
    fx = (before["fx"] + after["fx"]) / 2
    fy = (before["fy"] + after["fy"]) / 2
    fz, residual = prep.vertical_flux(before, after, fx, fy, interval)
    return prep.create_input(
        time, after, fx, fy, fz, residual, title=TITLE, source=SOURCE
    )


@lru_cache(3)  # each time is the end of one interval, and the start of the next
def make_layers(
    time: CfDateTime,
    files: str,
    levels: tuple[int, ...] | None,
    boundary: tuple[float, float],
    frequency: str,
) -> xr.Dataset:
    """Return the water in both layers at one time, and its transport with the wind.

    And precipitation and evaporation during the interval that ends at that time.
    """
    data = prep.check_input(read(time, files, levels, frequency))
    factor, offset = boundary
    in_levels = prep.from_pressure_levels(data, factor * data["ps"] + offset)
    water = in_levels["q"] * in_levels["dp"] / prep.GRAVITY  # kg m-2
    if "tcw" in data:  # add liquid water and ice, in proportion to the water vapour
        water = water * (data["tcw"] / water.sum("level"))

    layers = prep.integrate(in_levels, water)
    layers["precip"], layers["evap"] = data["precip"], data["evap"]
    return layers.astype("float32").load()


def read(
    time: CfDateTime, files: str, levels: tuple[int, ...] | None, frequency: str
) -> xr.Dataset:
    """Read all variables at one time, with the names and units of WAM2layers."""
    data = prep.era5.open_files(
        ["q", "u", "v"], time, files, "_pl"
    )  # kg kg-1 and m s-1
    if levels is not None:
        data = data.sel(level=list(levels))
    data["level"] = data["level"] * 100  # hPa to Pa

    names = ["sp", "d2m", "u10", "v10", "tp", "e", "tcw"]
    surface = prep.era5.open_files(names, time, files, optional=["tcw"])
    data["ps"] = surface["sp"]  # Pa
    data["qs"] = prep.era5.specific_humidity(surface["d2m"], surface["sp"])  # kg kg-1
    data["us"], data["vs"] = surface["u10"], surface["v10"]  # m s-1
    if "tcw" in surface:
        data["tcw"] = surface["tcw"]  # kg m-2

    # From totals in m to averages in kg m-2 s-1, both positive. Dew counts as rain
    tp, e = surface["tp"], surface["e"]
    seconds = pd.Timedelta(frequency).total_seconds()
    data["precip"] = 1000 * (tp.clip(min=0) + e.clip(min=0)) / seconds
    data["evap"] = 1000 * -e.clip(max=0) / seconds
    return data


def main(
    start: str | CfDateTime,
    end: str | CfDateTime,
    files: str = FILES,
    output: str = "wam_input",
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
    calendar: str = "standard",
) -> None:
    """Prepare all times from start up to and including end, with one file per day."""
    make_layers.cache_clear()  # the files may have changed since the last time
    for times in prep.times_by_day(start, end, frequency, calendar):
        hours = (prepare(time, files, levels, boundary, frequency) for time in times)
        file = prep.write_day(hours, output)
        prep.report_balance(file, frequency)


if __name__ == "__main__":
    main(**prep.read_arguments(__doc__, files=FILES, output="wam_input"))
