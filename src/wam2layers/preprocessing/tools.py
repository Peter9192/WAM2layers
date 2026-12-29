"""What the scripts for all datasets have in common: times, the vertical flux, and files."""

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.preprocessing import logger
from wam2layers.preprocessing.utils import add_bounds, log_once
from wam2layers.preprocessing.xarray_append import append_to_netcdf
from wam2layers.reference.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import get_grid_info, is_global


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


def layers_or_missing(
    make_layers: Callable[..., xr.Dataset],
    time: CfDateTime,
    *settings,
    like: xr.Dataset,
) -> xr.Dataset:
    """Return the layers at the start of an interval, or missing values if there is no input.

    At the very start of the data the transport is unknown, because it is an average between
    two times. But we still need the water at that time to start tracking.
    """
    try:
        return make_layers(time, *settings)
    except (FileNotFoundError, KeyError):
        logger.warning(
            f"No input data at {time}, so the transport in the interval that starts then is "
            "missing. You can track from the end of that interval."
        )
        return like * np.nan


def vertical_flux(
    before: xr.Dataset,
    after: xr.Dataset,
    fx: xr.DataArray,
    fy: xr.DataArray,
    interval: pd.Timedelta,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculate the vertical flux from the water balance of both layers.

    Arguments:
        before, after: datasets at the start and end of the interval, with the water in both
            layers (s, kg m-2). After also has precip and evap [kg m-2 s-1], averages over
            the interval
        fx, fy: average transport eastward and northward in both layers [kg m-1 s-1]
        interval: time between before and after

    Returns:
        fz: average flux from the upper to the lower layer [kg m-2 s-1]
        residual: water that appears, or vanishes if negative, without a cause in the input
            [kg m-2 s-1]. See calculate_fz
    """
    area, dy, dx = get_grid_info(after)
    fz, residual = calculate_fz(
        fx.values,
        fy.values,
        after["precip"].values,
        after["evap"].values,
        before["s"].values,
        after["s"].values,
        area=area[:, None],
        dy=dy,
        dx=dx,
        dt=interval.total_seconds(),
        periodic_x=is_global(after["longitude"].values),
    )
    return after["precip"].copy(data=fz), after["precip"].copy(data=residual)


def create_input(
    time: CfDateTime,
    s: xr.DataArray,
    fx: xr.DataArray,
    fy: xr.DataArray,
    fz: xr.DataArray,
    precip: xr.DataArray,
    evap: xr.DataArray,
    residual: xr.DataArray,
    attrs: dict[str, str],
) -> xr.Dataset:
    """Put everything that the tracking needs for one interval in a dataset.

    The water s is at the given time, all others are averages over the interval that ends
    then. The attributes describe the source of the data.
    """
    names = ["s", "fx", "fy", "evap", "precip", "fz", "residual"]
    ds = xr.Dataset(dict(zip(names, [s, fx, fy, evap, precip, fz, residual])))
    ds = ds.assign_coords(time=time).assign_attrs(attrs)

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


def report_balance(file: Path, frequency: str) -> None:
    """Log how much water appears and vanishes in a file, without a cause in the input."""
    with xr.open_dataset(file, use_cftime=True) as ds:
        residual, precip = ds["residual"].load(), ds["precip"].load()
        area, _, _ = get_grid_info(ds)
    known = residual.notnull()  # not at the edges, or at the very first time
    if not known.any():
        return

    weights = xr.DataArray(area, coords={"latitude": residual["latitude"]})
    seconds = pd.Timedelta(frequency).total_seconds()
    terms = [residual.clip(min=0), -residual.clip(max=0), precip.where(known)]
    appears, vanishes, rain = [
        float(term.weighted(weights).mean()) * seconds for term in terms
    ]
    log_once(
        logger,
        "Water balance: water appears in some columns and vanishes in others, without "
        "wind, rain or evaporation in the input to explain it. This residual is "
        "divided over both layers in proportion to their water, by the vertical flux.",
        level=logging.INFO,
    )
    logger.info(
        f"Water balance of {file.name[:10]}, average over the domain in mm per "
        f"{frequency}: {appears:.3g} appears, {vanishes:.3g} vanishes, "
        f"net {appears - vanishes:+.3g}. For comparison: {rain:.3g} rain"
    )
