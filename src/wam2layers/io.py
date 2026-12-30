"""Read and write the files of the tracking.

The tracking itself doesn't know about files: see `tracking.py`.
"""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import xarray as xr

from wam2layers import __version__
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, as_cftime
from wam2layers.utils.grid import add_bounds

logger = logging.getLogger(__name__)

FILE = "{date}_fluxes_storages.nc"  # with the input of one day
PREFIX = {"backward": "backtrack", "forward": "forwardtrack"}  # of the output files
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


def output_path(output_folder: str | Path, direction: str, time: CfDateTime) -> Path:
    """Return the name of an output file: after the direction, and the time where it ends."""
    return Path(output_folder) / f"{PREFIX[direction]}_{time:%Y-%m-%dT%H-%M}.nc"


def write_output(output: xr.Dataset, output_folder: str | Path) -> None:
    """Write the output of `track` to a file, with the names that these files have always had.

    Arguments:
        output: from `track`, with input from `read_input`. If it has a text with the config in
            its attributes, that is also in the file
        output_folder: it is created if it doesn't exist
    """
    direction = output.attrs["direction"]
    period = [output.start.item(), output.end.item()]
    output = output.drop_vars(["start", "end"])
    lower, upper = (output.isel(layer=i, drop=True) for i in [0, 1])
    if direction == "backward":
        period = period[::-1]  # it ends at the earliest time
        # All water evaporates into the lower layer
        fields = {"e_track": lower.found, "tagged_precip": output.tagged}
    else:
        fields = {
            "p_track_lower": lower.found,
            "p_track_upper": upper.found,
            "tagged_evap": output.tagged,
        }
    fields |= {
        "losses": output.left_domain + output.lost,
        "gains": output.gained,
        "s_track_lower_restart": lower.in_atmosphere,
        "s_track_upper_restart": upper.in_atmosphere,
    }

    ds = xr.Dataset(fields).astype("float32").expand_dims(time=period[1:])
    for name in ds.data_vars:
        ds[name].attrs = DATA_ATTRIBUTES[name]
    ds = add_bounds(ds)
    ds["time_bnds"] = (["time", "bnds"], [period])
    ds.attrs = {
        "title": f"WAM2Layers {direction}tracking output file",
        "history": f"created on {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} using wam2layers "
        f"version {__version__}; ",
        "source": "Moisture tracking applied to original data; UNKNOWN",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    }
    if "WAM2Layers_config" in output.attrs:
        ds.attrs["WAM2Layers_config"] = output.attrs["WAM2Layers_config"]

    encoding = {name: {"zlib": True, "complevel": 8} for name in ds.data_vars}
    for name in ["time", "time_bnds"]:
        encoding[name] = {"units": "seconds since 1900-01-01"}
    file = output_path(output_folder, direction, period[1])
    file.parent.mkdir(exist_ok=True, parents=True)
    ds.to_netcdf(file, encoding=encoding)
    logger.info(f"Wrote {file}")
