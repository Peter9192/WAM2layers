"""Read and write the files of the tracking.

The tracking itself doesn't know about files: see `tracking.py`.
"""

from collections.abc import Sequence
from datetime import timedelta
from itertools import pairwise

import xarray as xr

from wam2layers.preprocessing import close_balance
from wam2layers.utils.calendar import CfDateTime, as_cftime
from wam2layers.utils.grid import in_one_piece

FILE = "{date}_fluxes_storages.nc"  # with the input of one day
USE_CFTIME = xr.coders.CFDatetimeCoder(use_cftime=True)  # for other calendars


def in_box(grid: xr.Dataset, box: Sequence[float]) -> tuple[xr.DataArray, xr.DataArray]:
    """Return which rows and which columns are in a box.

    Arguments:
        grid: any data with a latitude and longitude
        box: west, south, east and north [degrees]. If west is larger than east, the box
            crosses the antimeridian
    """
    west, south, east, north = box
    after_west, before_east = west <= grid["longitude"], grid["longitude"] <= east
    if west <= east:
        in_longitude = after_west & before_east
    else:  # across the antimeridian
        in_longitude = after_west | before_east
    return (south <= grid["latitude"]) & (grid["latitude"] <= north), in_longitude


def select_domain(ds: xr.Dataset, domain: Sequence[float] | None) -> xr.Dataset:
    """Limit the data to a box (west, south, east, north), or use all data if it is None.

    All neighbouring columns come next to each other, also if there is no domain and the
    antimeridian splits the data in two. Otherwise the tracking would remove the tag on both
    sides of the split.
    """
    if domain is not None:
        in_latitude, in_longitude = in_box(ds, domain)
        ds = ds.sel(latitude=in_latitude, longitude=in_longitude)
    return in_one_piece(ds)


def open_input(files: str, date: str | CfDateTime) -> xr.Dataset:
    """Open the file with the input of one day.

    Arguments:
        files: path of the preprocessed files, with {date} in it. See `FILE`
        date: any time on that day, such as "2021-07-01T12:00"
    """
    file = files.format(date=str(date)[:10])
    return xr.open_dataset(file, decode_times=USE_CFTIME)


def add_transport(old: xr.Dataset) -> xr.Dataset:
    """Return data of older versions in the format of now, with the average transport.

    Older files have fx and fy at one moment instead of the average, no vertical flux, and a
    variable for each layer.
    """
    layers = old[["precip", "evap"]]
    for name in ["s", "fx", "fy"]:
        lower_and_upper = [old[f"{name}_lower"], old[f"{name}_upper"]]
        layers[name] = xr.concat(lower_and_upper, "layer")
    for name in ["fx", "fy"]:
        layers[name] = (layers[name].shift(time=1) + layers[name]) / 2
    return close_balance(layers)


def read_input(
    files: str,
    start: str | CfDateTime,
    end: str | CfDateTime,
    domain: Sequence[float] | None = None,
    calendar: str | None = None,
) -> xr.Dataset:
    """Return the input of the tracking from start to end, in memory.

    Don't read too much at once: a day of global hourly data on a grid of 0.25 degrees needs
    2 GB.

    Arguments:
        files: path of the preprocessed files, with {date} in it. See `FILE`
        start, end: such as "2021-07-01" or "2021-07-01T12:00"
        domain: only use the data in this box (west, south, east, north)
        calendar: of the times that we return. By default, it is that of the first file
    """
    if calendar is None:
        with open_input(files, start) as first_day:
            calendar = first_day.time.dt.calendar
    start, end = as_cftime(start, calendar), as_cftime(end, calendar)

    days, times = [], []
    day = start.replace(hour=0, minute=0, second=0)
    while not times or times[-1] < end:
        with open_input(files, day) as data:
            data = data.drop_vars(["residual", "time_bnds"], errors="ignore")
            data = data.convert_calendar(calendar, use_cftime=True)
            hours = data.indexes["time"]
            times.extend(hours)
            # From the last time before the start, to the first one after the end
            first = max(hours[hours <= start], default=hours[0])
            last = min(hours[hours >= end], default=hours[-1])
            data = data.sel(time=slice(first, last))
            days.append(select_domain(data, domain).load())
        day += timedelta(days=1)

    if times[0] > start:
        raise ValueError(f"The input starts at {times[0]}, but we need {start}")
    for before, after in pairwise(times):
        if after - before != times[1] - times[0]:
            raise ValueError(f"The input has no data between {before} and {after}")

    wam_input = xr.concat(days, "time")
    if "fz" not in wam_input:
        wam_input = add_transport(wam_input)
    check_transport(wam_input)
    return cut(wam_input[["s", "fx", "fy", "fz", "precip", "evap"]], start, end)


def check_transport(wam_input: xr.Dataset) -> None:
    """Stop if an interval has no transport. Otherwise we would continue as if there is no wind."""
    for before, after in pairwise(wam_input.indexes["time"]):
        if wam_input.fz.sel(time=after).isnull().all():
            raise ValueError(
                f"The transport between {before} and {after} is unknown, because the "
                f"preprocessing started at {after}. Preprocess that day again with the input "
                f"data of {before} available, or don't track before {after}."
            )


def cut(wam_input: xr.Dataset, start: CfDateTime, end: CfDateTime) -> xr.Dataset:
    """Return the input with exactly this start and end, also in between two of its times.

    Then the first or last interval becomes shorter: the water changes linearly, and all moves
    at a constant rate.
    """
    times = list(wam_input.indexes["time"])
    new_times = [start, *times[1:-1], end]
    if new_times == times:
        return wam_input
    water = wam_input.s.interp(time=new_times)
    return wam_input.assign_coords(time=new_times).assign(s=water)
