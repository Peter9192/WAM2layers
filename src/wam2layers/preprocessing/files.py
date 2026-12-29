"""Times to prepare, checks of the original data, and writing the input for the tracking."""

import argparse
import datetime as pydt
import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers import __version__
from wam2layers.preprocessing.xarray_append import append_to_netcdf
from wam2layers.reference.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import add_bounds, in_one_piece
from wam2layers.utils.logging import log_once

logger = logging.getLogger(__name__)


class ValidationError(Exception): ...


def read_arguments(description: str, **options: str) -> dict[str, str]:
    """Return the arguments with which a script was called: start, end, and the options.

    The options have a default value. The description is the text for --help.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("start", help="first time, such as 2021-07-01")
    parser.add_argument("end", help="last time, such as 2021-07-15 or 2021-07-14T23:00")
    for name, default in options.items():
        parser.add_argument(f"--{name}", default=default, help="default: %(default)s")
    return vars(parser.parse_args())


def times_by_day(
    start: str | CfDateTime,
    end: str | CfDateTime,
    frequency: str,
    calendar: str = "standard",
) -> list[xr.CFTimeIndex]:
    """Return all times from start up to and including end, as a list for each day.

    >>> [len(times) for times in times_by_day("2021-07-01", "2021-07-02T06:00", "6h")]
    [4, 2]
    """
    times = xr.date_range(
        start, end, freq=frequency, calendar=calendar, use_cftime=True
    )
    times = times.round("1min")  # avoids leap(micro)seconds
    return list(times.groupby(times.strftime("%Y-%m-%d")).values())


def check_input(data: xr.Dataset) -> xr.Dataset:
    """Stop if something is missing in the input. Return it with the region in one piece.

    See from_model_levels and from_pressure_levels for the variables and units. Data on model
    levels has dp, and other data has values at the surface. Both also need:

        ps: pressure at the surface [Pa]
        precip: precipitation, including dew [kg m-2 s-1, positive]
        evap: evaporation, without dew [kg m-2 s-1, positive]
    """
    on_levels = ["q", "u", "v"]
    at_surface = ["ps", "precip", "evap"]
    if "dp" in data:
        on_levels += ["dp"]
    else:
        at_surface += ["qs", "us", "vs"]

    grid = {"latitude", "longitude"}
    dims = {v: grid for v in at_surface} | {v: grid | {"level"} for v in on_levels}
    for var, expected in dims.items():
        if var not in data:
            raise ValidationError(f"Variable '{var}' is missing in the input: {data}")
        if set(data[var].dims) != expected:
            raise ValidationError(
                f"'{var}' has dimensions {data[var].dims}, but should have {expected}."
            )
    for var in data.data_vars:
        if missing := int(data[var].isnull().sum()):
            raise ValidationError(f"{missing} NaN values found in variable '{var}'")

    # A region has one gap at most: the part of the world that isn't in it
    longitude = data["longitude"].values
    steps = np.diff(longitude, append=longitude[0] + 360)
    if (steps > 1.5 * steps.min()).sum() > 1:
        raise ValidationError(
            "There are missing columns in the input data, so the transport is unknown."
        )

    joined = in_one_piece(data)
    if joined is not data:
        log_once(
            logger,
            "The region is split in two in the input, for example at the antimeridian. "
            "Putting it in one piece to calculate the transport.",
            level=logging.WARNING,
        )
    return joined


def create_input(
    time: CfDateTime,
    after: xr.Dataset,
    fx: xr.DataArray,
    fy: xr.DataArray,
    fz: xr.DataArray,
    residual: xr.DataArray,
    **attrs: str,
) -> xr.Dataset:
    """Put everything that the tracking needs for one interval in a dataset.

    The water (s, in after) is at the given time, all others are averages over the interval
    that ends then. The attributes describe the original data, such as title and source.
    """
    logger.info(time)
    ds = after.assign(fx=fx, fy=fy, fz=fz, residual=residual).assign_coords(time=time)
    ds.attrs = {
        "history": (
            f"created on {pydt.datetime.now(pydt.UTC):%Y-%m-%dT%H:%M:%SZ} "
            f"using wam2layers version {__version__}."
        ),
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    } | attrs

    # Only now, because this splits a region across the antimeridian in two
    ds = shift_longitude(ds)
    ds = ds.expand_dims("time").astype("float32")
    add_bounds(ds)

    # Variables lose the attributes of the input, because a flux is no longer the wind that
    # it was calculated from
    for var in ds.data_vars:
        ds[var].attrs.clear()
    ds["time"].attrs.update(standard_name="time", long_name="time", axis="T")
    for var in PREPROCESSED_DATA_ATTRIBUTES:
        ds[var].attrs.update(PREPROCESSED_DATA_ATTRIBUTES[var])
    return ds


def shift_longitude(ds: xr.Dataset) -> xr.Dataset:
    """Return dataset with longitude shifted to ISO 6709 standard."""
    longitude = ds["longitude"]
    if (longitude > 180).any() or (longitude < 0).any():
        log_once(logger, "Shifting longitude values to a range of -180 to 180 degrees.")
        ds = ds.assign_coords(longitude=(longitude + 180) % 360 - 180)
        return ds.sortby("longitude")
    return ds


def write_day(hours: Iterable[xr.Dataset], folder: str | Path) -> Path:
    """Write the input for each time of one day to a file, and return its path.

    It writes one time at a time, because a whole day of global data can be too much for the
    memory.
    """
    Path(folder).mkdir(parents=True, exist_ok=True)
    for i, ds in enumerate(hours):
        if i == 0:
            day = ds["time"].values[0].strftime("%Y-%m-%d")
            path = Path(folder) / f"{day}_fluxes_storages.nc"
            encoding = {var: dict(zlib=True, complevel=8) for var in ds.data_vars}
            encoding["time"] = {"units": "seconds since 1900-01-01"}
            ds.to_netcdf(path, unlimited_dims=["time"], mode="w", encoding=encoding)
        else:
            append_to_netcdf(path, ds, expanding_dim="time")
    return path
