# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ERA5 data on model levels for WAM2layers.

    uv run era5_model_levels.py 2021-07-01 2021-07-15 --output wam_input

What we need to know about ERA5:

- Wind, humidity and surface pressure are values at one time. The transport is an average
  over an hour, and we estimate it with the mean of the values at the start and end.
- Rain and evaporation are totals over the hour before their time, in m. So they only need
  another unit. Evaporation is negative; positive values are dew, which we add to the rain.
- The levels follow the terrain. Their pressure follows from the surface pressure and the
  coefficients a and b of the IFS model.
- The total column water also has liquid water and ice, that are not in the humidity.

To use other levels or another boundary between the layers, change the settings below.
"""

import argparse
import datetime as pydt
import logging
from functools import lru_cache
from importlib.resources import files as package_files
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.preprocessing.input_validation import check_input
from wam2layers.preprocessing.layers import (
    convert_to_kg_water,
    correct_total_water,
    from_model_levels,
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
from wam2layers.preprocessing.utils import accumulation_to_flux, log_once, midpoints
from wam2layers.utils.calendar import CfDateTime

logger = logging.getLogger(__name__)

# One file per variable per day, as our download script makes them
FILES = "ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
ALL_LEVELS = tuple(range(1, 138))
LEVELS = (20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120)
LEVELS += (123, 125, 128, 130, 131, 132, 133, 134, 135, 136, 137)
BOUNDARY = 111  # the lowest level in the upper layer

ATTRS = {
    "title": "ERA5 data preprocessed for use in WAM2layers",
    "history": (
        f"created on {pydt.datetime.now(pydt.UTC):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}."
    ),
    "source": (
        "ECMWF Reanalysis v5 (ERA5), "
        "www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"
    ),
    "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
    "Conventions": "CF-1.6",
}


def download(start: str, end: str, files: str = FILES) -> None:
    """Download the data that `read` needs, from the day before start until end."""
    # TODO: use scripts/download_era5_ml.py in the repository, with a key for the CDS from
    # the environment. Skip files that are already there
    raise NotImplementedError("Use scripts/download_era5_ml.py in our repository.")


def prepare(
    time: CfDateTime,
    files: str = FILES,
    levels: tuple[int, ...] = LEVELS,
    boundary: int = BOUNDARY,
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
    time: CfDateTime, files: str, levels: tuple[int, ...], boundary: int, frequency: str
) -> xr.Dataset:
    """Return the water in both layers at one time, and its transport with the wind.

    And precipitation and evaporation during the interval that ends at that time.
    """
    data = check_input(read(time, files, levels, frequency), "model_levels")
    levels_data = from_model_levels(data[["u", "v", "q", "dp"]], boundary)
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
    time: CfDateTime, files: str, levels: tuple[int, ...], frequency: str
) -> xr.Dataset:
    """Read all variables at one time, with the names and units of WAM2layers."""
    data = xr.Dataset()
    for name in ["q", "u", "v"]:  # kg kg-1 and m s-1
        data[name] = read_variable(name, time, files, "_ml").sel(level=list(levels))
    data["ps"] = read_variable("sp", time, files)  # Pa
    data["dp"] = level_thickness(data["ps"], levels)  # Pa
    data["precip"], data["evap"] = rain_and_evaporation(  # kg m-2 s-1
        read_variable("tp", time, files), read_variable("e", time, files), frequency
    )
    try:
        data["tcw"] = read_variable("tcw", time, files)  # kg m-2
    except FileNotFoundError:
        log_once(logger, "No total column water in the input; using water vapour only")
    return data


def read_variable(
    name: str, time: CfDateTime, files: str, levtype: str = ""
) -> xr.DataArray:
    """Read one variable at one time."""
    file = files.format(
        year=time.year,
        month=time.month,
        day=time.day,
        hour=time.hour,
        minute=time.minute,
        levtype=levtype,
        variable=name,
    )
    return open_file(file).sel(time=time)


@lru_cache(maxsize=16)  # opening a file takes time, and it has all hours of a day
def open_file(file: str) -> xr.DataArray:
    """Open a file, with the names of the old and the new Climate Data Store."""
    data = xr.open_dataarray(file, use_cftime=True)
    names = {
        "valid_time": "time",
        "model_level": "level",
        "pressure_level": "level",
        "lev": "level",
    }
    return data.rename({old: new for old, new in names.items() if old in data.coords})


def rain_and_evaporation(
    tp: xr.DataArray, e: xr.DataArray, frequency: str
) -> tuple[xr.DataArray, xr.DataArray]:
    """Convert totals in m to averages in kg m-2 s-1, both positive. Dew counts as rain."""
    precip = np.maximum(tp, 0) + np.maximum(e, 0)
    evap = np.abs(np.minimum(e, 0))
    return (
        accumulation_to_flux(precip, input_frequency=frequency),
        accumulation_to_flux(evap, input_frequency=frequency),
    )


def level_thickness(ps: xr.DataArray, levels: tuple[int, ...]) -> xr.DataArray:
    """Return the difference in pressure between the top and bottom of each level [Pa]."""
    a, b = get_edges(levels)
    # The first edge gets a dummy level, that disappears again when taking the difference
    coords = {"level": [-1, *levels]}
    p_edge = xr.DataArray(a, coords) + xr.DataArray(b, coords) * ps
    return p_edge.diff("level")


def get_edges(levels: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return the coefficients a and b at the edges of a subset of the levels.

    The edge between two levels is halfway, so that together they are the whole atmosphere.
    """
    a, b = load_era5_ab()
    if tuple(levels) == ALL_LEVELS:
        return a, b

    index = np.array(levels) - 1  # level 1 is the first
    a_edge = midpoints(midpoints(a)[index])
    b_edge = midpoints(midpoints(b)[index])
    return np.array([a[0], *a_edge, a[-1]]), np.array([b[0], *b_edge, b[-1]])


def load_era5_ab() -> tuple[np.ndarray, np.ndarray]:
    """Load the coefficients a and b at the edges of all levels."""
    folder = package_files("wam2layers.preprocessing")
    table = pd.read_csv(folder / "tableERA5model_to_pressure.csv")
    return table["a [Pa]"].values, table["b"].values


def main(
    start: str | CfDateTime,
    end: str | CfDateTime,
    files: str = FILES,
    output: str | Path = "wam_input",
    levels: tuple[int, ...] = LEVELS,
    boundary: int = BOUNDARY,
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
    main(**vars(parser.parse_args()))
