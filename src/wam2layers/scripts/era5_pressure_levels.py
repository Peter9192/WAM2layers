# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[cds]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ERA5 data on pressure levels for WAM2layers.

    uv run era5_pressure_levels.py 2021-07-01 2021-07-15 --output wam_input

Add --download to get the data first, for example with --area -50 30 30 60.

What we need to know about ERA5:

- Wind, humidity and surface pressure are values at one time. The transport is an average
  over an hour, and we estimate it with the mean of the values at the start and end.
- Rain and evaporation are totals over the hour before their time, in m. So they only need
  another unit. Evaporation is negative; positive values are dew, which we add to the rain.
- Pressure levels are points, also below the surface. So we add the values at the surface
  and interpolate. ERA5 has the dew point there instead of the humidity.
- The total column water also has liquid water and ice, that are not in the humidity.

To use other levels or another boundary between the layers, change the settings below.
Reading the files works the same as for model levels, so those functions come from there.
"""

import argparse
import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd
import xarray as xr

from wam2layers.preprocessing.input_validation import check_input
from wam2layers.preprocessing.layers import (
    convert_to_kg_water,
    correct_total_water,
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
from wam2layers.preprocessing.utils import calculate_humidity, log_once
from wam2layers.scripts.era5_model_levels import (
    ATTRS,
    FILES,
    HOURS,
    days_to_download,
    download_surface,
    file_name,
    rain_and_evaporation,
    read_variable,
    retrieve,
)
from wam2layers.utils.calendar import CfDateTime

logger = logging.getLogger(__name__)

LEVELS = (100, 200, 300, 400, 500, 550, 600, 650, 700, 750)  # hPa. None uses all levels
LEVELS += (775, 800, 825, 850, 875, 900, 925, 950, 975, 1000)
# The pressure at the boundary between the layers is a factor times the surface pressure, plus
# an offset [Pa]. This follows the same level of the IFS model as in the script for model levels
BOUNDARY = (0.72878581, 7438.803223)


def download(
    start: str,
    end: str,
    files: str = FILES,
    area: tuple[float, float, float, float] | None = None,
    levels: tuple[int, ...] = LEVELS,
) -> None:
    """Download the data that `read` needs from the Climate Data Store (CDS).

    This needs an account and a key: https://cds.climate.copernicus.eu/how-to-api. Files that
    you already have are skipped, so you can stop and continue later.

    The area is west, south, east, north. Without it, you get the whole world.
    """
    names = {
        "u": "u_component_of_wind",
        "v": "v_component_of_wind",
        "q": "specific_humidity",
    }
    for day in days_to_download(start, end):
        surface = ["tp", "e", "sp", "tcw", "d2m", "u10", "v10"]
        download_surface(surface, day, files, area)
        for name, long_name in names.items():
            request = {
                "product_type": ["reanalysis"],
                "variable": [long_name],
                "pressure_level": [str(level) for level in levels],
                "date": f"{day:%Y-%m-%d}",
                "time": HOURS,
            }
            file = file_name(files, name, day, "_pl")
            retrieve("reanalysis-era5-pressure-levels", request, file, area)


def prepare(
    time: CfDateTime,
    files: str = FILES,
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
) -> xr.Dataset:
    """Return everything that the tracking needs for the interval that ends at this time."""
    logger.info(time)
    interval = pd.Timedelta(frequency)
    settings = (files, levels, boundary, frequency)
    after = make_layers(time, *settings)
    before = layers_or_missing(make_layers, time - interval, *settings, like=after)

    fx = (before["fx"] + after["fx"]) / 2
    fy = (before["fy"] + after["fy"]) / 2
    fz, residual = vertical_flux(before, after, fx, fy, interval)
    s, precip, evap = after["s"], after["precip"], after["evap"]
    return create_input(time, s, fx, fy, fz, precip, evap, residual, ATTRS)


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
    data = check_input(read(time, files, levels, frequency), "pressure_levels")
    surface = data[["us", "vs", "qs", "ps"]]
    factor, offset = boundary
    levels_data = from_pressure_levels(
        data[["u", "v", "q"]], surface, factor * surface["ps"] + offset
    )
    water = convert_to_kg_water(levels_data["q"], levels_data["dp"])
    if "tcw" in data:
        water, correction = correct_total_water(water, data["tcw"])
        if time.hour == 0:
            logger.info(
                f"Total column water / vapour: {correction.mean():.4f} on average"
            )

    layers = integrate(levels_data, water)
    layers["precip"], layers["evap"] = data["precip"], data["evap"]
    return layers.astype("float32").load()


def read(
    time: CfDateTime, files: str, levels: tuple[int, ...] | None, frequency: str
) -> xr.Dataset:
    """Read all variables at one time, with the names and units of WAM2layers."""
    data = xr.Dataset()
    for name in ["q", "u", "v"]:  # kg kg-1 and m s-1
        data[name] = read_variable(name, time, files, "_pl")
    if levels is not None:
        data = data.sel(level=list(levels))
    data["level"] = data["level"] * 100  # hPa to Pa

    data["ps"] = read_variable("sp", time, files)  # Pa
    dew_point = read_variable("d2m", time, files)  # K
    data["qs"] = calculate_humidity(dew_point, data["ps"])  # kg kg-1
    data["us"] = read_variable("u10", time, files)  # m s-1
    data["vs"] = read_variable("v10", time, files)
    data["precip"], data["evap"] = rain_and_evaporation(  # kg m-2 s-1
        read_variable("tp", time, files), read_variable("e", time, files), frequency
    )
    try:
        data["tcw"] = read_variable("tcw", time, files)  # kg m-2
    except FileNotFoundError:
        log_once(logger, "No total column water in the input; using water vapour only")
    return data


def main(
    start: str | CfDateTime,
    end: str | CfDateTime,
    files: str = FILES,
    output: str | Path = "wam_input",
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
    calendar: str = "standard",
) -> None:
    """Prepare all times from start up to and including end, with one file per day."""
    Path(output).mkdir(parents=True, exist_ok=True)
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
    parser.add_argument(
        "--download", action="store_true", help="download missing files"
    )
    parser.add_argument(
        "--area",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="area to download; default: the whole world",
    )
    arguments = vars(parser.parse_args())
    area = arguments.pop("area")
    if arguments.pop("download"):
        download(arguments["start"], arguments["end"], arguments["files"], area)
    main(**arguments)
