# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ARCO-ERA5 for WAM2layers: ERA5 in the cloud, so you don't need to download it.

    uv run arco_era5.py 2021-07-01 2021-07-15 --output wam_input

What we need to know about ARCO-ERA5:

- It has the same data as ERA5, so see era5_pressure_levels.py for the variables. They have
  longer names here.
- It is stored per hour, for the whole world and all 37 levels. So this always reads
  everything, and the output is global.
- The calendar is proleptic Gregorian. Use the same in the config for the tracking.

To use fewer levels or another boundary between the layers, change the settings below.
"""

import argparse
import logging
from functools import cache, lru_cache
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
from wam2layers.preprocessing.utils import calculate_humidity
from wam2layers.scripts import era5_model_levels
from wam2layers.scripts.era5_model_levels import rain_and_evaporation
from wam2layers.utils.calendar import CfDateTime

logger = logging.getLogger(__name__)

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVELS = None  # hPa, for example (500, 700, 850, 1000). None uses all levels
# The pressure at the boundary between the layers is a factor times the surface pressure, plus
# an offset [Pa]. This follows the same level of the IFS model as in the script for model levels
BOUNDARY = (0.72878581, 7438.803223)

NAMES = {  # in ARCO-ERA5, and here
    "u_component_of_wind": "u",  # m s-1
    "v_component_of_wind": "v",
    "specific_humidity": "q",  # kg kg-1
    "10m_u_component_of_wind": "us",
    "10m_v_component_of_wind": "vs",
    "surface_pressure": "ps",  # Pa
    "2m_dewpoint_temperature": "dew_point",  # K
    "total_column_water": "tcw",  # kg m-2
    "total_precipitation": "tp",  # m
    "evaporation": "e",
}

ATTRS = era5_model_levels.ATTRS | {
    "title": "ARCO-ERA5 data preprocessed for use in WAM2layers",
    "source": (
        "ARCO-ERA5: An Analysis-Ready Cloud-Optimized Reanalysis Dataset, "
        "https://github.com/google-research/arco-era5, "
        "ECMWF Reanalysis v5 (ERA5), "
        "www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"
    ),
    "references": (
        "doi.org/10.5281/zenodo.7010594, "
        "doi.org/10.5194/esd-5-471-2014, "
        "https://ams.confex.com/ams/103ANNUAL/meetingapp.cgi/Paper/415842"
    ),
}


def prepare(
    time: CfDateTime,
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
) -> xr.Dataset:
    """Return everything that the tracking needs for the interval that ends at this time."""
    logger.info(time)
    interval = pd.Timedelta(frequency)
    settings = (levels, boundary, frequency)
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
    levels: tuple[int, ...] | None,
    boundary: tuple[float, float],
    frequency: str,
) -> xr.Dataset:
    """Return the water in both layers at one time, and its transport with the wind.

    And precipitation and evaporation during the interval that ends at that time.
    """
    data = check_input(read(time, levels, frequency), "pressure_levels")
    surface = data[["us", "vs", "qs", "ps"]]
    factor, offset = boundary
    levels_data = from_pressure_levels(
        data[["u", "v", "q"]], surface, factor * surface["ps"] + offset
    )
    water = convert_to_kg_water(levels_data["q"], levels_data["dp"])
    water, correction = correct_total_water(water, data["tcw"])
    if time.hour == 0:
        logger.info(f"Total column water / vapour: {correction.mean():.4f} on average")

    layers = integrate(levels_data, water)
    layers["precip"], layers["evap"] = data["precip"], data["evap"]
    return layers.astype("float32").load()


def read(
    time: CfDateTime, levels: tuple[int, ...] | None, frequency: str
) -> xr.Dataset:
    """Read all variables at one time, with the names and units of WAM2layers."""
    data = open_arco().sel(time=time).load().rename(NAMES)
    if levels is not None:
        data = data.sel(level=list(levels))
    data["level"] = data["level"] * 100  # hPa to Pa

    data["qs"] = calculate_humidity(data["dew_point"], data["ps"])  # kg kg-1
    data["precip"], data["evap"] = rain_and_evaporation(  # kg m-2 s-1
        data["tp"], data["e"], frequency
    )
    return data.drop_vars(["dew_point", "tp", "e"])


@cache
def open_arco() -> xr.Dataset:
    """Open the variables that we need. This only reads the metadata."""
    data = xr.open_zarr(
        URL, chunks=None, use_cftime=True, storage_options={"token": "anon"}
    )
    valid = slice(data.attrs["valid_time_start"], data.attrs["valid_time_stop"])
    return data[list(NAMES)].sel(time=valid)


def main(
    start: str | CfDateTime,
    end: str | CfDateTime,
    output: str | Path = "wam_input",
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
    calendar: str = "proleptic_gregorian",
) -> None:
    """Prepare all times from start up to and including end, with one file per day."""
    Path(output).mkdir(parents=True, exist_ok=True)
    make_layers.cache_clear()  # the files may have changed since the last time
    for times in times_by_day(start, end, frequency, calendar):
        hours = (prepare(time, levels, boundary, frequency) for time in times)
        file = write_day(hours, output)
        report_balance(file, frequency)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("start", help="first time, such as 2021-07-01")
    parser.add_argument("end", help="last time, such as 2021-07-15 or 2021-07-14T23:00")
    parser.add_argument("--output", default="wam_input", help="default: %(default)s")
    main(**vars(parser.parse_args()))
