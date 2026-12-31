"""Read and write the files of the tracking.

The tracking itself doesn't know about files: see `tracking.py`.
"""

import json
import logging
import time as clock
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import shapefile
import shapely
import xarray as xr

from wam2layers import __version__
from wam2layers.preprocessing import close_balance
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, as_cftime
from wam2layers.utils.grid import add_bounds, in_one_piece

logger = logging.getLogger(__name__)

FILE = "{date}_fluxes_storages.nc"  # with the input of one day
PREFIX = {"backward": "backtrack", "forward": "forwardtrack"}  # of the output files
Box = tuple[float, float, float, float]  # west, south, east, north [degrees]
USE_CFTIME = xr.coders.CFDatetimeCoder(use_cftime=True)  # for other calendars


def in_box(grid: xr.Dataset, box: Sequence[float]) -> tuple[xr.DataArray, xr.DataArray]:
    """Return which rows and which columns are in a box.

    Arguments:
        grid: any data with a latitude and longitude
        box: west, south, east and north [degrees]. If west is larger than east, the box
            crosses the antimeridian
    """
    west, south, east, north = box
    if south >= north:
        raise ValueError(f"In the box {box}, south should be smaller than north")
    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError(f"In the box {box}, longitudes should be from -180 to 180")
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
    """Return which part of each grid cell is inside the shapes in a file, from 0 to 1.

    All shapes together are one region.

    Arguments:
        file: the shapefile, with latitudes and longitudes
        grid: any data with the latitude and longitude of the grid cells
    """
    shapes = [shapely.geometry.shape(s) for s in shapefile.Reader(file).shapes()]
    shape = shapely.union_all(shapes)
    if len(shapes) > 1:
        logger.info(f"All {len(shapes)} shapes in {file} are one tagging region")
    latitude, longitude = grid["latitude"].values, grid["longitude"].values
    half_y = abs(latitude[1] - latitude[0]) / 2
    half_x = (longitude[1] - longitude[0]) % 360 / 2
    x, y = np.meshgrid(longitude, latitude)
    cells = shapely.box(x - half_x, y - half_y, x + half_x, y + half_y)
    inside = shapely.area(shapely.intersection(cells, shape)) / shapely.area(cells)
    dims = ["latitude", "longitude"]
    return xr.DataArray(inside, {d: grid[d] for d in dims}, dims, "tagging_region")


def load_region(region: str | Path | Sequence[float], grid: xr.Dataset) -> xr.DataArray:
    """Return the tagging region on the grid of the input: 1 inside, and 0 outside.

    Arguments:
        region: a netCDF file, a shapefile, or a box (west, south, east, north). In a netCDF
            file it can move: then it also has a time dimension
        grid: the input of the tracking, or any data with the same latitude and longitude. A
            netCDF file can be larger than this, but not smaller
    """
    if not isinstance(region, str | Path):
        in_latitude, in_longitude = in_box(grid, region)
        return xr.where(in_latitude & in_longitude, 1, 0)
    if Path(region).suffix == ".shp":
        return read_shapefile(region, grid)
    mask = xr.open_dataarray(region)
    try:
        return mask.sel(latitude=grid.latitude, longitude=grid.longitude)
    except KeyError as error:
        raise ValueError(f"{region} has another grid than the input.") from error


def region_in_period(
    region: xr.DataArray, start: CfDateTime, end: CfDateTime
) -> xr.DataArray:
    """Return a moving region at the times in some period.

    A region that doesn't move stays as it is.
    """
    if "time" not in region.dims:
        return region
    region = region.convert_calendar(start.calendar, use_cftime=True)
    # As in the tracking, the region is where it was at the nearest time in its file
    nearest = region.time.sel(time=[start, end], method="nearest").values
    return region.sel(time=slice(*nearest))


def load_region_of_output(output: xr.Dataset) -> xr.DataArray | None:
    """Return the tagging region of some output, while we tagged. See `load_region`."""
    settings = json.loads(output.attrs.get("WAM2Layers_config", "{}"))
    region = settings.get("tagging_region")
    if region is None or (isinstance(region, str) and not Path(region).exists()):
        logger.warning(
            f"No outline of the tagging region, because we can't find {region}"
        )
        return None
    calendar = output.start.item().calendar
    period = [
        as_cftime(settings[f"tagging_{name}_date"], calendar)
        for name in ["start", "end"]
    ]
    return region_in_period(load_region(region, output), *period)


def open_input(files: str, date: str | CfDateTime) -> xr.Dataset:
    """Open the file with the input of one day.

    Arguments:
        files: path or URL of the preprocessed files, with {date} in it. See `FILE`
        date: any time on that day, such as "2021-07-01T12:00"
    """
    file = files.format(date=str(date)[:10])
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
        files: path or URL of the preprocessed files, with {date} in it. See `FILE`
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


def select_period(
    wam_input: xr.Dataset, start: str | CfDateTime, end: str | CfDateTime
) -> xr.Dataset:
    """Return the part of the input with exactly this start and end, such as "2021-07-01T12:00"."""
    calendar = wam_input.time.dt.calendar
    start, end = as_cftime(start, calendar), as_cftime(end, calendar)
    wam_input = wam_input.convert_calendar(calendar, use_cftime=True)
    times = wam_input.indexes["time"]
    if not times[0] <= start < end <= times[-1]:
        raise ValueError(
            f"The input is from {times[0]} to {times[-1]}, so it can't be used from {start} to {end}"
        )
    first, last = max(times[times <= start]), min(times[times >= end])
    return cut(wam_input.sel(time=slice(first, last)), start, end)


def output_path(output_folder: str | Path, direction: str, time: CfDateTime) -> Path:
    """Return the name of an output file: after the direction, and the time where it ends."""
    return Path(output_folder) / f"{PREFIX[direction]}_{time:%Y-%m-%dT%H-%M}.nc"


def write_output(output: xr.Dataset, output_folder: str | Path) -> None:
    """Write the output of `track` to a file, with the names that these files have always had.

    Arguments:
        output: from `track`, with input from `read_input`. Its attributes are also in the file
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
        "lost": output.lost,
        "gains": output.gained,
        "flux_factor": output.flux_factor,
        "tagged_region": output.tagged_region,
        "s_track_lower_restart": lower.in_atmosphere,
        "s_track_upper_restart": upper.in_atmosphere,
    }

    ds = xr.Dataset(fields).astype("float32").expand_dims(time=period[1:])
    for name in ds.data_vars:
        ds[name].attrs = DATA_ATTRIBUTES[name]
    ds = add_bounds(ds)
    ds["time_bnds"] = (["time", "bnds"], [period])
    ds.attrs = output.attrs | {
        "title": f"WAM2Layers {direction}tracking output file",
        "history": f"created on {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} using wam2layers "
        f"version {__version__}; ",
        "source": f"Moisture tracking applied to {output.attrs['input']}",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    }

    encoding = {name: {"zlib": True, "complevel": 8} for name in ds.data_vars}
    for name in ["time", "time_bnds"]:
        encoding[name] = {"units": "seconds since 1900-01-01"}
    file = output_path(output_folder, direction, period[1])
    file.parent.mkdir(exist_ok=True, parents=True)
    ds.to_netcdf(file, encoding=encoding)
    logger.info(f"Wrote {file}")


def list_output(output_folder: str | Path, files: str = "*track_*.nc") -> list[Path]:
    """Return the output files of a run, in the order of the tracking.

    Arguments:
        output_folder: with the output files
        files: only use files with a name like this, for if there is more than one run in the
            folder
    """
    periods, settings = {}, {}
    for file in Path(output_folder).glob(files):
        with xr.open_dataset(file, decode_times=USE_CFTIME) as ds:
            periods[file] = ds.time_bnds.values[
                0
            ].tolist()  # backward, from late to early
            settings[file] = [ds.attrs.get(k) for k in ["timestep", "mixing", "input"]]
    if not periods:
        raise FileNotFoundError(f"No output files {files} in {output_folder}")

    backward = min(periods.values())[0] > min(periods.values())[1]
    order = sorted(periods, key=periods.get, reverse=backward)
    advice = (
        "Are they from different runs? Then use an output folder for each run, or choose the "
        "files, such as --files 'backtrack_2021-07-*.nc'"
    )
    for one, other in pairwise(order):
        names = f"{one.name} and {other.name} in {output_folder}"
        if periods[one][1] != periods[other][0]:
            raise ValueError(
                f"The periods of {names} don't follow each other. {advice}"
            )
        if settings[one] != settings[other]:
            logger.warning(f"The settings of {names} are different. {advice}")
    return order


def read_output(file: str | Path) -> xr.Dataset:
    """Return the output in a file, as `track` gave it.

    Use `combine` to add up several files. The output is also the `previous` of `track`, to
    continue from there.
    """
    with xr.open_dataset(file, decode_times=USE_CFTIME) as ds:
        ds = ds.load()
    period = sorted(ds.time_bnds.values[0])  # backward, it ends at the earliest time
    ds = ds.isel(time=0, drop=True)
    nothing = xr.zeros_like(ds.losses)
    # Files of older versions don't have these. There, what is lost is part of left_domain
    lost = ds.get("lost", nothing)
    flux_factor = ds.get("flux_factor", nothing * np.nan)

    if "e_track" in ds:
        direction, tagged, found = "backward", ds.tagged_precip, [ds.e_track, nothing]
    else:
        direction, tagged = "forward", ds.tagged_evap
        found = [ds.p_track_lower, ds.p_track_upper]
    in_atmosphere = [ds.s_track_lower_restart, ds.s_track_upper_restart]
    layers = {"dim": "layer", "coords": "minimal", "compat": "override"}
    output = xr.Dataset(
        {
            "tagged": tagged,
            "found": xr.concat(found, **layers),
            "left_domain": ds.losses - lost,
            "lost": lost,
            "gained": ds.gains,
            "in_atmosphere": xr.concat(in_atmosphere, **layers),
            "flux_factor": flux_factor,
            "tagged_region": ds.get("tagged_region", (tagged > 0).astype(float)),
        },
        attrs=ds.attrs | {"direction": direction},
    )
    return output.assign_coords(
        layer=["lower", "upper"], start=period[0], end=period[1]
    )
