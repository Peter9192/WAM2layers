"""Read and write the files of the tracking.

The tracking itself doesn't know about files: see `tracking.py`.
"""

import logging
from datetime import timedelta

import xarray as xr

from wam2layers.utils.calendar import CfDateTime, as_cftime

logger = logging.getLogger(__name__)

FILE = "{date}_fluxes_storages.nc"  # with the input of one day
USE_CFTIME = xr.coders.CFDatetimeCoder(use_cftime=True)  # for other calendars


def open_input(files: str, date: str | CfDateTime) -> xr.Dataset:
    """Open the file with the input of one day.

    Arguments:
        files: path of the preprocessed files, with {date} in it. See `FILE`
        date: any time on that day, such as "2021-07-01T12:00"
    """
    return xr.open_dataset(files.format(date=str(date)[:10]), decode_times=USE_CFTIME)


def read_input(
    files: str, start: str | CfDateTime, end: str | CfDateTime
) -> xr.Dataset:
    """Return the input of the tracking from start to end, in memory.

    Don't read too much at once: a day of global hourly data on a grid of 0.25 degrees needs
    2 GB.

    Arguments:
        files: path of the preprocessed files, with {date} in it. See `FILE`
        start, end: such as "2021-07-01" or "2021-07-01T12:00"
    """
    with open_input(files, start) as first_day:
        calendar = first_day.time.dt.calendar
    start, end = as_cftime(start, calendar), as_cftime(end, calendar)

    days = []
    day = start.replace(hour=0, minute=0, second=0)
    while day <= end:
        with open_input(files, day) as data:
            days.append(data.sel(time=slice(start, end)).load())
        day += timedelta(days=1)
    names = ["s", "fx", "fy", "fz", "precip", "evap"]
    return xr.concat([data[names] for data in days], "time")
