# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

    uv run cmip6.py 2010-01-01 2010-02-01 --files "cmip/{variable}_*.nc"

What we need to know about CMIP6:

- Wind and humidity come from the table 6hrPlevPt (ua, va, hus, uas, vas, huss), and surface
  pressure from 6hrLev (ps). They are values at one time. The transport is an average over
  6 hours, and we estimate it with the mean of the values at the start and end.
- Other tables have averages of the wind. Don't take the mean of two times for those. The
  average transport is also not the average wind times the average humidity.
- Rain and evaporation (pr, hfls) come from the table 3hr. They are averages over 3 hours,
  with their time in the middle, so we combine two of them.
- Evaporation is a latent heat flux. It is positive; negative values are dew, which we add
  to the rain.
- Many models store their data from south to north, and some use another calendar.

To use other levels or another boundary between the layers, change the settings below.
"""

import argparse
import logging
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.preprocessing.input_validation import check_input
from wam2layers.preprocessing.layers import (
    convert_to_kg_water,
    from_pressure_levels,
    integrate,
)
from wam2layers.preprocessing.tools import (
    create_input,
    layers_or_missing,
    report_balance,
    times_by_day,
    vertical_flux,
    write_day,
)
from wam2layers.utils.calendar import CfDateTime, get_calendar_type

logger = logging.getLogger(__name__)

FILES = "{variable}_*.nc"
LEVELS = None  # Pa. None uses all levels that humidity and wind have in common
# The pressure at the boundary between the layers is a factor times the surface pressure, plus
# an offset [Pa]. This follows the same level of the IFS model as in the script for model levels
BOUNDARY = (0.72878581, 7438.803223)

LATENT_HEAT = 2.45e6  # J kg-1, at about 20 degrees C. From 2.5 (0 degrees) to 2.4 (50)


def download(start: str, end: str, files: str = FILES) -> None:
    """Download the data that `read` needs, from 6 hours before start until end."""
    # TODO: search and download from ESGF, for example with intake-esgf or esgpull, that
    # ESMValTool also supports. Skip files that are already there
    raise NotImplementedError(
        "Use scripts/download_MPI_cmip_data.sh in our repository."
    )


def prepare(
    time: CfDateTime,
    files: str = FILES,
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "6h",
) -> xr.Dataset:
    """Return everything that the tracking needs for the interval that ends at this time."""
    logger.info(time)
    interval = pd.Timedelta(frequency)
    settings = (files, levels, boundary)
    after = make_layers(time, *settings)
    before = layers_or_missing(make_layers, time - interval, *settings, like=after)

    fx = (before["fx"] + after["fx"]) / 2
    fy = (before["fy"] + after["fy"]) / 2
    fz, residual = vertical_flux(before, after, fx, fy, interval)
    s, precip, evap = after["s"], after["precip"], after["evap"]
    return create_input(time, s, fx, fy, fz, precip, evap, residual, {})


@lru_cache(3)  # each time is the end of one interval, and the start of the next
def make_layers(
    time: CfDateTime,
    files: str,
    levels: tuple[int, ...] | None,
    boundary: tuple[float, float],
) -> xr.Dataset:
    """Return the water in both layers at one time, and its transport with the wind.

    And precipitation and evaporation during the interval that ends at that time.
    """
    data = check_input(read(time, files, levels), "pressure_levels")
    surface = data[["us", "vs", "qs", "ps"]]
    factor, offset = boundary
    levels_data = from_pressure_levels(
        data[["u", "v", "q"]], surface, factor * surface["ps"] + offset
    )
    water = convert_to_kg_water(levels_data["q"], levels_data["dp"])
    layers = integrate(levels_data, water)
    layers["precip"], layers["evap"] = data["precip"], data["evap"]
    return layers.astype("float32").load()


def read(time: CfDateTime, files: str, levels: tuple[int, ...] | None) -> xr.Dataset:
    """Read all variables at one time, with the names and units of WAM2layers."""
    on_levels = {
        name: open_variable(files, cmip_name).sel(time=time)
        for name, cmip_name in {"q": "hus", "u": "ua", "v": "va"}.items()
    }
    if levels is None:
        in_all = set.intersection(*[set(x["level"].values) for x in on_levels.values()])
        levels = sorted(in_all, reverse=True)
    data = xr.Dataset({k: x.sel(level=list(levels)) for k, x in on_levels.items()})

    names = {"ps": "ps", "qs": "huss", "us": "uas", "vs": "vas"}  # Pa, kg kg-1, m s-1
    for name, cmip_name in names.items():
        data[name] = open_variable(files, cmip_name).sel(time=time)

    rain = combine_3hourly(open_variable(files, "pr")).sel(time=time)
    evaporation = combine_3hourly(open_variable(files, "hfls")).sel(time=time)
    evaporation = evaporation / LATENT_HEAT  # W m-2 to kg m-2 s-1
    data["precip"] = np.maximum(rain, 0) - np.minimum(evaporation, 0)  # with dew
    data["evap"] = np.maximum(evaporation, 0)
    return data.sortby("latitude", ascending=False).load()


@cache
def open_variable(files: str, name: str) -> xr.DataArray:
    """Open a variable, that can be in more files with a period each."""
    pattern = Path(files.format(variable=name))
    paths = sorted(pattern.parent.glob(pattern.name))
    if not paths:
        raise FileNotFoundError(f"No files found like {pattern}")
    datasets = [xr.open_dataset(f, chunks={"time": 1}, use_cftime=True) for f in paths]
    data = xr.concat(datasets, dim="time")[name]
    names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
    return data.rename({old: new for old, new in names.items() if old in data.coords})


def combine_3hourly(data: xr.DataArray) -> xr.DataArray:
    """Average over 6 hours, with the time at the end instead of in the middle."""
    first = data["time"][0].dt
    if (first.hour, first.minute) != (1, 30):
        msg = (
            f"'{data.name}' should start at 01:30, and not at {data['time'].values[0]}"
        )
        raise ValueError(msg)
    end = data["time"].values[::2] + pd.Timedelta("4h30m")
    in_pairs = [
        data.isel(time=slice(i, None, 2)).assign_coords(time=end) for i in (0, 1)
    ]
    return (in_pairs[0] + in_pairs[1]) / 2


def main(
    start: str | CfDateTime,
    end: str | CfDateTime,
    files: str = FILES,
    output: str | Path = "wam_input",
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "6h",
    calendar: str | None = None,
) -> None:
    """Prepare all times from start up to and including end, with one file per day."""
    Path(output).mkdir(parents=True, exist_ok=True)
    if calendar is None:
        calendar = get_calendar_type(open_variable(files, "ua"))
    make_layers.cache_clear()  # the files may have changed since the last time
    for times in times_by_day(start, end, frequency, calendar):
        hours = (prepare(time, files, levels, boundary, frequency) for time in times)
        file = write_day(hours, output)
        report_balance(file, frequency)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("start", help="first time, such as 2021-07-01")
    parser.add_argument("end", help="last time, such as 2021-07-15 or 2021-07-14T23:00")
    parser.add_argument("--files", default=FILES, help="default: %(default)s")
    parser.add_argument("--output", default="wam_input", help="default: %(default)s")
    main(**vars(parser.parse_args()))
