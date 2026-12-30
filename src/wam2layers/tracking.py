"""Follow water through the atmosphere, forward or backward in time.

The function `track` goes through all steps. All water is in kg per grid cell, so the size of
the cells and the length of the timestep only matter when we read and write. Arrays are
[layer, latitude, longitude]. The lower layer comes first, and the first row is in the north.
"""

import logging
import time as clock
from bisect import bisect_right
from datetime import UTC, datetime
from itertools import pairwise
from math import ceil
from pathlib import Path

import numpy as np
import shapefile
import shapely
import xarray as xr

from wam2layers import __version__
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import cftime_from_iso, round_cftime
from wam2layers.utils.grid import (
    add_bounds,
    get_cell_sizes,
    in_one_piece,
    is_global,
)
from wam2layers.utils.logging import log_once
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)

FILE = "{time:%Y-%m-%d}_fluxes_storages.nc"  # with the input of one day
USE_CFTIME = xr.coders.CFDatetimeCoder(use_cftime=True)
NAMES = {  # of the output files, of what we tag, and of what we find in each layer
    "backward": ("backtrack", "tagged_precip", ["e_track"]),
    "forward": ("forwardtrack", "tagged_evap", ["p_track_lower", "p_track_upper"]),
}


def in_box(grid, box):
    """Return which rows and which columns are in a box (west, south, east, north)."""
    west, south, east, north = box
    after_west, before_east = west <= grid["longitude"], grid["longitude"] <= east
    if west <= east:
        in_longitude = after_west & before_east
    else:  # across the antimeridian
        in_longitude = after_west | before_east
    return (south <= grid["latitude"]) & (grid["latitude"] <= north), in_longitude


def select_domain(ds, domain):
    """Limit the data to a box (west, south, east, north), or use all data if it is None.

    All neighbouring columns come next to each other, also if there is no domain and the
    antimeridian splits the data in two. Otherwise the tracking would remove the tag on both
    sides of the split.
    """
    if domain is not None:
        in_latitude, in_longitude = in_box(ds, domain)
        ds = ds.sel(latitude=in_latitude, longitude=in_longitude)
    return in_one_piece(ds)


def read_shapefile(file, grid):
    """Return which part of each grid cell is inside the first shape in a file."""
    shape = shapely.geometry.shape(shapefile.Reader(file).shape(0))
    latitude, longitude = grid["latitude"].values, grid["longitude"].values
    half_y = abs(latitude[1] - latitude[0]) / 2
    half_x = (longitude[1] - longitude[0]) % 360 / 2
    x, y = np.meshgrid(longitude, latitude)
    cells = shapely.box(x - half_x, y - half_y, x + half_x, y + half_y)
    inside = shapely.area(shapely.intersection(cells, shape)) / shapely.area(cells)
    dims = ["latitude", "longitude"]
    return xr.DataArray(inside, {d: grid[d] for d in dims}, dims, "tagging_region")


def load_region(region, grid, domain, output):
    """Return the tagging region on the grid of the input: 1 inside, and 0 outside.

    The region is a netCDF file, a shapefile, or a box (west, south, east, north). In a netCDF
    file it can move: then it also has a time dimension. What we
    make of a shapefile is written to a debug folder in the output folder.
    """
    if not isinstance(region, str | Path):
        in_latitude, in_longitude = in_box(grid, region)
        return xr.where(in_latitude & in_longitude, 1, 0)

    if Path(region).suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = read_shapefile(region, grid)
        logger.info("Writing mask to debug folder.")
        debug = Path(output) / "debug"
        debug.mkdir(exist_ok=True, parents=True)
        mask.to_dataset().to_netcdf(debug / "tagging_region.nc")
        return mask

    mask = select_domain(xr.open_dataarray(region), domain)
    try:
        xr.align(mask, grid, join="exact")
    except ValueError as exc:
        raise ValueError(f"{region} has another grid than the input.") from exc
    return mask.transpose(..., "latitude", "longitude")


def add_transport(before, after, seconds, periodic):
    """Return the data at the end of an interval, with the average transport during it.

    Files of older versions have fx and fy at one moment instead of the average, no vertical
    flux, and a variable for each layer. This does the same as the preprocessing does now.
    """
    log_once(
        logger,
        "This input was made with an older version of WAM2layers, and doesn't have the "
        "vertical flux yet. It is now calculated during tracking, which is slower. This "
        "may stop working in a future version, so we recommend to preprocess your data "
        "again. See https://github.com/WAM2layers/WAM2layers/blob/main/CHANGELOG.md",
        level=logging.WARNING,
    )
    s0, s1 = (np.stack([ds.s_lower, ds.s_upper]) for ds in [before, after])
    fx = sum(np.stack([ds.fx_lower, ds.fx_upper]) for ds in [before, after]) / 2
    fy = sum(np.stack([ds.fy_lower, ds.fy_upper]) for ds in [before, after]) / 2
    area, dy, dx = get_cell_sizes(after)
    fz, _ = calculate_fz(
        fx,
        fy,
        after.precip.values,
        after.evap.values,
        s0,
        s1,
        area=area,
        dy=dy,
        dx=dx,
        dt=seconds,
        periodic_x=periodic,
    )
    dims = ["latitude", "longitude"]
    after["fz"] = (dims, fz)
    for name, values in {"s": s1, "fx": fx, "fy": fy}.items():
        after[name] = (["layer", *dims], values)
    return s0, after


def open_input(files, time):
    """Open the file of the day of some time. All times are cftime, for other calendars."""
    file = files.format(time=time)
    if file.startswith("http"):
        return open_from_server(file)
    return xr.open_dataset(file, decode_times=USE_CFTIME)


def open_from_server(url):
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


def select_time(data, time):
    """Return the data at one time. As text, that also works if the calendars differ in name."""
    return data.sel(time=time.strftime("%Y-%m-%dT%H:%M:%S")).squeeze("time")


def region_at(region, time):
    """Return the tagging region. If it moves, take the nearest time in the file."""
    if "time" in region.dims:
        region = region.sel(time=time, method="nearest")
    return region.values


def get_input_times(example, start, end):
    """Return all times in the input that we need, also just before the start and after the end."""
    # The calendars can differ in name, such as standard and proleptic_gregorian
    # A file with only one time does have the start and end of its interval
    times = example.time if example.time.size > 1 else example.time_bnds[0]
    first, second = (
        cftime_from_iso(time.isoformat(), start.calendar) for time in times.values[:2]
    )
    length = second - first
    begin = (start - first) // length
    finish = -((first - end) // length)  # rounded up
    return [first + i * length for i in range(begin, finish + 1)]


def read_interval(files, input_times, start, end, domain, periodic):
    """Return the water at the start and end of an interval, and all that moves in between.

    This is a whole interval of the input, or a part of it if tracking starts or ends there.
    """
    i = bisect_right(input_times, start) - 1
    t0, t1 = input_times[i], input_times[i + 1]
    with open_input(files, t0) as data:
        is_old = "fz" not in data
        before = select_time(data if is_old else data[["s"]], t0)
        before = select_domain(before, domain).load()
    with open_input(files, t1) as data:
        data = select_time(data.drop_vars("time_bnds", errors="ignore"), t1)
        data = select_domain(data, domain).load()
    if not is_old and np.isnan(data.fz).all():
        # Otherwise we would continue as if there is no wind
        raise ValueError(
            f"The transport between {t0} and {t1} is unknown, because the preprocessing "
            f"started at {t1}. Preprocess that day again with the input data of {t0} "
            f"available, or don't track before {t1}."
        )

    if is_old:
        length = (t1 - t0).total_seconds()
        s0, data = add_transport(before, data, length, periodic)
    else:
        s0 = before.s.values
    s1 = data.s.values
    water_at_start = s0 + (start - t0) / (t1 - t0) * (s1 - s0)
    water_at_end = s0 + (end - t0) / (t1 - t0) * (s1 - s0)

    area, dy, dx = get_cell_sizes(data)
    seconds = (end - start).total_seconds()
    return {
        "start": water_at_start * area,
        "end": water_at_end * area,
        "eastward": data.fx.values * dy * seconds,
        "northward": data.fy.values * dx * seconds,
        # Unknown at the edges, but there we remove the tag anyway
        "downward": np.nan_to_num(data.fz.values) * area * seconds,
        "rain": data.precip.values * area * seconds,
        "evaporation": data.evap.values * area * seconds,
    }


def reverse(interval):
    """Return the same interval back in time: all water moves in the opposite direction."""
    return interval | {
        "start": interval["end"],
        "end": interval["start"],
        "eastward": -interval["eastward"],
        "northward": -interval["northward"],
        "downward": -interval["downward"],
    }


def split(interval, n_steps):
    """Go through equal steps: the water changes linearly, and all moves at a constant rate."""
    start, end = interval["start"], interval["end"]
    moves = {k: v / n_steps for k, v in interval.items() if k not in ["start", "end"]}
    for i in range(n_steps):
        yield {
            "start": start + i / n_steps * (end - start),
            "end": start + (i + 1) / n_steps * (end - start),
            **moves,
        }


def limit(step, mixing):
    """Return a step in which no more water moves than there is.

    At most half of the water in a cell moves to its neighbours. This is a safety margin: it
    leaves water for the vertical flux, that can empty the cell further, so that storages don't
    become negative. The exchange between the layers can at most empty the smallest one.
    """
    # TODO: make 1/2 configurable? And why is the limit for the exchange not 'just' the water in
    # the layer where it comes from?
    most = step["start"] / 2
    sideways = abs(step["eastward"]) + abs(step["northward"])
    factor = most / np.maximum(sideways, most)
    smallest = ((step["start"] + step["end"]) / 2).min(axis=0) / (1 + mixing)
    return step | {
        "wind_factor": factor,  # 1 if there was no need to limit the wind
        "eastward": step["eastward"] * factor,
        "northward": step["northward"] * factor,
        "downward": np.clip(step["downward"], -smallest, smallest),
    }


def to_layers(step):
    """Return the rain out of both layers, and the evaporation into the lower one."""
    rain = step["rain"] * step["start"] / step["start"].sum(axis=0)
    evaporation = np.stack([step["evaporation"], 0 * step["evaporation"]])
    return rain, evaporation


def advect(fraction, eastward, northward, periodic=False):
    """Return how the tag changes by the wind: water takes along the fraction where it was."""
    # Between each cell and the one to the west. If periodic, the first follows the last
    flow = (np.roll(eastward, 1, axis=2) + eastward) / 2
    if not periodic:
        flow[:, :, 0] = 0
    moves = flow * np.where(flow > 0, np.roll(fraction, 1, axis=2), fraction)
    change = moves - np.roll(moves, -1, axis=2)

    # Between each row and the one to the south
    flow = (northward[:, :-1] + northward[:, 1:]) / 2
    moves = flow * np.where(flow > 0, fraction[:, 1:], fraction[:, :-1])
    change[:, :-1] += moves
    change[:, 1:] -= moves
    return change


def exchange(fraction, downward, mixing):
    """Return how the tag changes by water that moves between the layers.

    There is also extra mixing: the same amount goes up and down.
    """
    lower, upper = fraction
    moves = downward * np.where(downward > 0, upper, lower)
    moves += mixing * abs(downward) * (upper - lower)
    return np.stack([moves, -moves])


def find_edge(shape, periodic):
    """Return True for the cells along the edge of the grid. We remove the tag there."""
    edge = np.ones(shape, dtype=bool)
    edge[1:-1, slice(None) if periodic else slice(1, -1)] = False
    return edge


def make_it_fit(tag, water):
    """Return a tag that is not negative, and not more than all water, with what we changed."""
    # What doesn't fit in one layer goes to the other one
    too_much = np.maximum(tag - water, 0)
    tag = tag - too_much + too_much[::-1]
    fits = np.clip(tag, 0, water)
    lost = np.maximum(tag - fits, 0).sum(axis=0)
    gained = np.maximum(fits - tag, 0).sum(axis=0)
    return fits, lost, gained


def output_path(output, direction, time):
    """Return the name of the output file for some time."""
    return Path(output) / f"{NAMES[direction][0]}_{time.strftime('%Y-%m-%dT%H-%M')}.nc"


def write(output, direction, grid, period, tag, totals, attributes):
    """Write what we found in some period, and the tag at the end of it, in mm."""
    _, time = period
    _, tagged_name, found_names = NAMES[direction]
    fields = {
        tagged_name: totals["tagged"].sum(axis=0),
        **dict(zip(found_names, totals["found"])),
        "losses": totals["left"] + totals["lost"],
        "gains": totals["gained"],
        "s_track_lower_restart": tag[0],
        "s_track_upper_restart": tag[1],
    }
    area = get_cell_sizes(grid)[0]
    dims = ["latitude", "longitude"]
    coords = {name: grid[name] for name in dims}
    ds = xr.Dataset({k: (dims, v / area) for k, v in fields.items()}, coords)
    for name in ds.data_vars:
        ds[name].attrs = DATA_ATTRIBUTES[name]
    ds.attrs = {
        "title": f"WAM2Layers {direction}tracking output file",
        "history": f"created on {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} using wam2layers "
        f"version {__version__}; ",
        "source": "Moisture tracking applied to original data; UNKNOWN",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
        **(attributes or {}),
    }
    ds = ds.expand_dims(time=[time])
    ds = add_bounds(ds)
    ds = ds.astype("float32")
    ds["time_bnds"] = (["time", "bnds"], [period])

    Path(output).mkdir(exist_ok=True, parents=True)
    file = output_path(output, direction, time)
    encoding = {name: {"zlib": True, "complevel": 8} for name in ds.data_vars}
    for name in ["time", "time_bnds"]:
        encoding[name] = {"units": "seconds since 1900-01-01"}
    ds.to_netcdf(file, encoding=encoding)
    logger.info(f"Wrote {file}")


def read_restart(output, direction, grid, time):
    """Return the tag at the end of an earlier run."""
    ds = xr.open_dataset(output_path(output, direction, time)).isel(time=0)
    tag = np.stack([ds.s_track_lower_restart, ds.s_track_upper_restart])
    return tag * get_cell_sizes(grid)[0]


def track(
    start,
    end,
    region,
    tagging,
    direction="backward",
    files=f"wam_input/{FILE}",
    output="wam_output",
    domain=None,
    output_frequency="1D",
    calendar="standard",
    timestep=600,
    mixing=3,
    periodic=None,
    restart=False,
    attributes=None,
):
    """Tag the rain (backward) or evaporation (forward) of a region, and follow it.

    Arguments:
        start, end: first and last time, such as "2021-07-01". The start is always before
            the end, also if we track backward
        region: what to tag: a netCDF file, a shapefile, or a box (west, south, east, north)
        tagging: only tag between these two times
        direction: "backward" tags rain, to find where it evaporated. "forward" tags
            evaporation, to find where it rains out
        files: name of the preprocessed files, with {time} for the date
        output: folder for the results
        domain: only use the data in this box (west, south, east, north)
        output_frequency: time between two output files
        calendar: calendar of the input
        timestep: in seconds. It becomes shorter if it doesn't fit in the interval of the input
        mixing: extra exchange between the layers, as a factor of the net vertical flux
        periodic: whether the first and last column are neighbours. By default, this
            follows from the longitudes
        restart: continue from the output of an earlier run that ended where this one starts
        attributes: extra information to store in the output files
    """
    start, end, tag_from, tag_until = (
        cftime_from_iso(time, calendar) for time in [start, end, *tagging]
    )
    backward = direction == "backward"
    example = select_domain(open_input(files, start), domain)
    grid = example[["latitude", "longitude"]]
    region = load_region(region, grid, domain, output)
    if periodic is None:
        periodic = is_global(example.longitude.values)
    shape = (2, grid.latitude.size, grid.longitude.size)
    edge = find_edge(shape[1:], periodic)

    tag = np.zeros(shape)
    if restart:
        tag = read_restart(output, direction, grid, end if backward else start)
    totals = {
        "tagged": 0 * tag,
        "found": 0 * tag,
        "left": 0 * tag[0],
        "lost": 0 * tag[0],
        "gained": 0 * tag[0],
    }

    progress = ProgressTracker(tag, grid, Path(output))

    input_times = get_input_times(example, start, end)
    length = (input_times[1] - input_times[0]).total_seconds()
    if length % timestep:
        logger.info(
            f"Timestep shortened from {timestep} to {length / ceil(length / timestep):g} "
            f"seconds, so that a whole number fits in the interval of the input"
        )
    times = [start, *[t for t in input_times if start < t < end], end]
    intervals = list(pairwise(times))
    last_output = times[-1] if backward else times[0]
    for before, after in reversed(intervals) if backward else intervals:
        interval = read_interval(files, input_times, before, after, domain, periodic)
        if backward:
            interval = reverse(interval)
            before, after = after, before
        n_steps = ceil(abs(after - before).total_seconds() / timestep)
        step_times = [
            before + i * (after - before) / n_steps for i in range(n_steps + 1)
        ]

        for time, end_time, step in zip(
            step_times[:-1], step_times[1:], split(interval, n_steps)
        ):
            is_tagged = tag_from <= time + (end_time - time) / 2 <= tag_until
            step = limit(step, mixing)
            for factor in step["wind_factor"][::-1]:
                progress.track_stability_correction(factor, time)
            rain, evaporation = to_layers(step)
            enters, leaves = (rain, evaporation) if backward else (evaporation, rain)

            # All that moves takes along the fraction that was tagged at the start
            # TODO: apply terms in successive steps instead of all at once?
            fraction = np.minimum(tag / step["start"], 1)
            tagged = is_tagged * region_at(region, time) * enters
            found = fraction * leaves
            tag = tag + tagged - found
            tag += advect(fraction, step["eastward"], step["northward"], periodic)
            tag += exchange(fraction, step["downward"], mixing)

            # TODO: treat water that appears or vanishes without a cause (in ERA5, or because
            # we limit the wind) the same in both directions. Now it gets no tag if it appears
            # in the direction of the tracking, and leaves its tag behind if it vanishes. But
            # what appears forward in time, vanishes backward. So forward, water that appears
            # gets no tag, while backward, its tag stays, as if the water had been there all
            # along. See "Forward and backward don't agree" in docs/exploration.md

            # What reaches the edge leaves the domain
            left = edge * tag.sum(axis=0)
            tag, lost, gained = make_it_fit(tag * ~edge, step["end"])

            totals["tagged"] += tagged
            totals["found"] += found
            totals["left"] += left
            totals["lost"] += lost
            totals["gained"] += gained

            is_output_time = end_time == round_cftime(
                end_time, output_frequency, "floor"
            )
            if is_output_time or end_time in (times[0], times[-1]):
                progress.print_progress(end_time, totals, tag)
                period = (last_output, end_time)
                write(output, direction, grid, period, tag, totals, attributes)
                last_output = end_time
                totals = {name: 0 * total for name, total in totals.items()}

    logger.info("Experiment complete.")
