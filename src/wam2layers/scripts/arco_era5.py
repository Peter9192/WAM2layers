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
- It is stored per hour, for the whole world and all 37 pressure levels. So this
  always reads everything, and the output is global. The 137 model levels of ERA5 are not in
  this dataset.
- The calendar is proleptic Gregorian. Use the same in the config for the tracking.

To use fewer levels or another boundary between the layers, change the settings below.
"""

from functools import cache, lru_cache

import pandas as pd
import xarray as xr

import wam2layers.preprocessing as prep
from wam2layers.utils.calendar import CfDateTime

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVELS = None  # hPa, for example (500, 700, 850, 1000). None uses all levels
# The pressure at the boundary between the layers is a factor times the surface pressure, plus
# an offset [Pa]. This follows the same level of the IFS model as in the script for model levels
BOUNDARY = (0.72878581, 7438.803223)
TITLE = "ARCO-ERA5 data preprocessed for use in WAM2layers"
SOURCE = (
    "ARCO-ERA5: An Analysis-Ready Cloud-Optimized Reanalysis Dataset, "
    "https://github.com/google-research/arco-era5, "
    "https://ams.confex.com/ams/103ANNUAL/meetingapp.cgi/Paper/415842, "
    "ECMWF Reanalysis v5 (ERA5), "
    "www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"
)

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


def prepare(
    time: CfDateTime,
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
) -> xr.Dataset:
    """Return everything that the tracking needs for the interval that ends at this time."""
    interval = pd.Timedelta(frequency)
    after = make_layers(time, levels, boundary, frequency)
    try:
        before = make_layers(time - interval, levels, boundary, frequency)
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
    levels: tuple[int, ...] | None,
    boundary: tuple[float, float],
    frequency: str,
) -> xr.Dataset:
    """Return the water in both layers at one time, and its transport with the wind.

    And precipitation and evaporation during the interval that ends at that time.
    """
    data = prep.check_input(read(time, levels, frequency))
    factor, offset = boundary
    in_levels = prep.from_pressure_levels(data, factor * data["ps"] + offset)
    water = in_levels["q"] * in_levels["dp"] / prep.GRAVITY  # kg m-2
    # Add liquid water and ice, in proportion to the water vapour
    water = water * (data["tcw"] / water.sum("level"))

    layers = prep.integrate(in_levels, water)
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
    data["qs"] = prep.era5.specific_humidity(data["dew_point"], data["ps"])  # kg kg-1

    # From totals in m to averages in kg m-2 s-1, both positive. Dew counts as rain
    tp, e = data["tp"], data["e"]
    seconds = pd.Timedelta(frequency).total_seconds()
    data["precip"] = 1000 * (tp.clip(min=0) + e.clip(min=0)) / seconds
    data["evap"] = 1000 * -e.clip(max=0) / seconds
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
    output: str = "wam_input",
    levels: tuple[int, ...] | None = LEVELS,
    boundary: tuple[float, float] = BOUNDARY,
    frequency: str = "1h",
    calendar: str = "proleptic_gregorian",
) -> None:
    """Prepare all times from start up to and including end, with one file per day."""
    make_layers.cache_clear()  # the files may have changed since the last time
    for times in prep.times_by_day(start, end, frequency, calendar):
        hours = (prepare(time, levels, boundary, frequency) for time in times)
        file = prep.write_day(hours, output)
        prep.report_balance(file, frequency)


if __name__ == "__main__":
    main(**prep.read_arguments(__doc__, output="wam_input"))
