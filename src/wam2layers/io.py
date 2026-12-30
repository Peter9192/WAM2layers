"""Read and write the files of the tracking.

These are ordinary functions that return or take xarray datasets. The tracking itself doesn't
know about files: see `tracking.py`.
"""

import logging
import time as clock
from collections.abc import Sequence
from datetime import timedelta
from itertools import groupby
from pathlib import Path

import numpy as np
import shapefile
import shapely
import xarray as xr

from wam2layers.preprocessing import close_balance
from wam2layers.utils.calendar import CfDateTime, as_cftime
from wam2layers.utils.grid import in_one_piece

logger = logging.getLogger(__name__)

FILE = "{time:%Y-%m-%d}_fluxes_storages.nc"  # with the input of one day
PREFIX = {"backward": "backtrack", "forward": "forwardtrack"}  # of the output files
USE_CFTIME = xr.coders.CFDatetimeCoder(use_cftime=True)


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


def read_shapefile(file: str | Path, grid: xr.Dataset) -> xr.DataArray:
    """Return which part of each grid cell is inside the first shape in a file, from 0 to 1.

    Arguments:
        file: the shapefile, with latitudes and longitudes
        grid: any data with the latitude and longitude of the grid cells
    """
    shape = shapely.geometry.shape(shapefile.Reader(file).shape(0))
    latitude, longitude = grid["latitude"].values, grid["longitude"].values
    half_y = abs(latitude[1] - latitude[0]) / 2
    half_x = (longitude[1] - longitude[0]) % 360 / 2
    x, y = np.meshgrid(longitude, latitude)
    cells = shapely.box(x - half_x, y - half_y, x + half_x, y + half_y)
    inside = shapely.area(shapely.intersection(cells, shape)) / shapely.area(cells)
    dims = ["latitude", "longitude"]
    return xr.DataArray(inside, {d: grid[d] for d in dims}, dims, "tagging_region")


def load_region(
    region: str | Path | Sequence[float],
    grid: xr.Dataset,
    domain: Sequence[float] | None = None,
    output_folder: str | Path | None = None,
) -> xr.DataArray:
    """Return the tagging region on the grid of the input: 1 inside, and 0 outside.

    Arguments:
        region: a netCDF file, a shapefile, or a box (west, south, east, north). In a netCDF
            file it can move: then it also has a time dimension
        grid: the input of the tracking, or any data with the same latitude and longitude
        domain: the box (west, south, east, north) that was used to read the input, if any
        output_folder: if given, what we make of a shapefile is written to a debug folder here,
            so that you can check it
    """
    if not isinstance(region, str | Path):
        in_latitude, in_longitude = in_box(grid, region)
        return xr.where(in_latitude & in_longitude, 1, 0)

    if Path(region).suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = read_shapefile(region, grid)
        if output_folder is not None:
            logger.info("Writing mask to debug folder.")
            debug = Path(output_folder) / "debug"
            debug.mkdir(exist_ok=True, parents=True)
            mask.to_dataset().to_netcdf(debug / "tagging_region.nc")
        return mask

    mask = select_domain(xr.open_dataarray(region), domain)
    try:
        xr.align(mask, grid[["latitude", "longitude"]], join="exact")
    except ValueError as exc:
        raise ValueError(f"{region} has another grid than the input.") from exc
    return mask.transpose(..., "latitude", "longitude")


def open_input(files: str, time: CfDateTime) -> xr.Dataset:
    """Open the file with the input of one day. All times are cftime, for other calendars.

    Arguments:
        files: path or URL of the preprocessed files, with {time} for the date. See `FILE`
        time: any time on that day
    """
    file = files.format(time=time)
    if file.startswith("http"):
        return open_from_server(file)
    return xr.open_dataset(file, decode_times=USE_CFTIME)


def open_from_server(url: str) -> xr.Dataset:
    """Open a file on a server (OPeNDAP), without downloading all of it.

    Reading the times sometimes fails, so try again after half a second, and wait twice as
    long each time: 4 minutes at most.
    """
    settings = {"engine": "netcdf4", "cache": False, "decode_times": USE_CFTIME}
    for attempt in range(8):
        try:
            return xr.open_dataset(url, **settings)
        except IndexError as error:
            delay = 0.5 * 2**attempt * np.random.uniform(1, 2)
            logger.debug(f"Reading failed ({error}), trying again after {delay:.1f} s")
            clock.sleep(delay)
    return xr.open_dataset(url, **settings)


def get_input_step(example: xr.Dataset) -> timedelta:
    """Return the time between two times in the input."""
    # A file with only one time does have the start and end of its interval
    times = example.time if example.time.size > 1 else example.time_bnds[0]
    return times.values[1] - times.values[0]


def get_input_times(
    example: xr.Dataset, start: CfDateTime, end: CfDateTime
) -> list[CfDateTime]:
    """Return all times in the input that we need, also just before the start and after the end.

    Arguments:
        example: the input of any day. All other days should have the same step in time
    """
    # The calendars can differ in name, such as standard and proleptic_gregorian
    first = as_cftime(example.time.values[0], start.calendar)
    step = get_input_step(example)
    begin = (start - first) // step
    finish = -((first - end) // step)  # rounded up
    return [first + i * step for i in range(begin, finish + 1)]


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
    calendar: str = "standard",
) -> xr.Dataset:
    """Return the input of the tracking from start to end, in memory.

    If these are in between two times in the input, the first or last interval becomes shorter:
    the water changes linearly, and all moves at a constant rate. Don't read too much at once:
    a day of global hourly data on a grid of 0.25 degrees is about 1 GB.

    Arguments:
        files: path or URL of the preprocessed files, with {time} for the date. See `FILE`
        start, end: such as "2021-07-01" or "2021-07-01T12:00"
        domain: only use the data in this box (west, south, east, north)
        calendar: calendar of the input

    Returns:
        water and transport in two layers, in the units of `INPUT_VARIABLES`. The value of s is
        at each time, and all others are averages over the interval that ends there
    """
    start, end = as_cftime(start, calendar), as_cftime(end, calendar)
    with open_input(files, start) as example:
        times = get_input_times(example, start, end)

    days = []
    for _, times_of_day in groupby(times, lambda time: time.strftime("%Y-%m-%d")):
        wanted = [time.strftime("%Y-%m-%dT%H:%M") for time in times_of_day]
        with open_input(files, as_cftime(wanted[0], calendar)) as data:
            available = data.time.dt.strftime("%Y-%m-%dT%H:%M")
            if missing := set(wanted) - set(available.values):
                raise ValueError(
                    f"The input has no data at {', '.join(sorted(missing))}"
                )
            data = data.drop_vars("time_bnds", errors="ignore")
            data = data.isel(time=np.isin(available, wanted))
            days.append(select_domain(data, domain).load())
    data = xr.concat(days, "time") if len(days) > 1 else days[0]
    data = data.assign_coords(time=times)

    if "fz" not in data:
        data = add_transport(data)
    unknown = data.fz[1:].isnull().all(["latitude", "longitude"]).values
    if unknown.any():
        # Otherwise we would continue as if there is no wind
        i = unknown.argmax()
        raise ValueError(
            f"The transport between {times[i]} and {times[i + 1]} is unknown, because the "
            f"preprocessing started at {times[i + 1]}. Preprocess that day again with the "
            f"input data of {times[i]} available, or don't track before {times[i + 1]}."
        )

    data = data[["s", "fx", "fy", "fz", "precip", "evap"]]
    cut = [start, *times[1:-1], end]
    if cut != times:
        data = data.assign(s=data.s.interp(time=cut).assign_coords(time=times))
        data = data.assign_coords(time=cut)
    return data.transpose("time", "layer", "latitude", "longitude")


def output_path(output_folder: str | Path, direction: str, time: CfDateTime) -> Path:
    """Return the name of the output file for some time."""
    return (
        Path(output_folder)
        / f"{PREFIX[direction]}_{time.strftime('%Y-%m-%dT%H-%M')}.nc"
    )


def write_output(output: xr.Dataset, output_folder: str | Path, direction: str) -> None:
    """Write the output of `track`. The file is named after the time where it ended.

    Arguments:
        output: from `track` or `combine`
        output_folder: it is created if it doesn't exist
        direction: "backward" or "forward", for the name of the file
    """
    file = output_path(output_folder, direction, output.time.values[0])
    file.parent.mkdir(exist_ok=True, parents=True)
    fields = output.drop_vars("time_bnds").astype("float32")
    encoding = {name: {"zlib": True, "complevel": 8} for name in output.data_vars}
    for name in ["time", "time_bnds"]:
        encoding[name] = {"units": "seconds since 1900-01-01"}
    output.assign(fields).to_netcdf(file, encoding=encoding)
    logger.info(f"Wrote {file}")
