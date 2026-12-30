"""Track moisture, forward or backward in time."""

import logging
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from wam2layers.tracking.core import (
    advect,
    exchange,
    limit_exchange,
    limit_wind,
    make_it_fit,
    reverse,
    split,
    to_layers,
)
from wam2layers.tracking.io import (
    get_intervals,
    load_grid,
    load_restart,
    load_tagging_region,
    read_interval,
    region_at,
    write_output,
)
from wam2layers.utils.calendar import cftime_from_iso, round_cftime
from wam2layers.utils.grid import get_boundary
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)


def track(
    start,
    end,
    region,
    tagging_start,
    tagging_end,
    direction,
    input_folder="wam_input",
    output_folder="wam_output",
    domain=None,
    periodic=False,
    timestep=600,
    mixing=3,
    input_frequency="1h",
    output_frequency="1D",
    calendar="standard",
    restart=False,
    attributes=None,
):
    """Tag the rain or evaporation of a region, and find out where it came from or goes.

    Arguments:
        start, end: first and last time, such as "2021-07-01T00:00". The start is always
            before the end, also if we track backward
        region: what to tag: a netCDF file, a shapefile, or a box [west, south, east, north]
        tagging_start, tagging_end: only tag between these times
        direction: "backward" tags rain, to find where it evaporated. "forward" tags
            evaporation, to find where it rains out
        input_folder: folder or URL with preprocessed data
        output_folder: folder for the results
        domain: only use the data in this box [west, south, east, north]
        periodic: whether the data goes all around the world
        timestep: in seconds. It becomes shorter if it doesn't fit in the input frequency
        mixing: extra exchange between the layers, relative to the net vertical flux
        input_frequency: time between two times in the input
        output_frequency: time between two output files
        calendar: calendar of the input
        restart: continue from the output of an earlier run that ended where this one starts
        attributes: extra information to store in the output files
    """
    start, end, tagging_start, tagging_end = (
        cftime_from_iso(time, calendar)
        for time in [start, end, tagging_start, tagging_end]
    )
    backward = direction == "backward"
    output_folder = Path(output_folder).absolute()
    output_folder.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output will be written to {output_folder}.")

    domain = tuple(domain) if domain else None
    grid = load_grid(start, input_folder, domain)
    region = load_tagging_region(region, grid, domain, output_folder)
    shape = (2, grid["latitude"].size, grid["longitude"].size)
    edge = get_boundary(np.zeros(shape[1:]), periodic)

    # All water is in kg per grid cell, as an array with [layer, latitude, longitude]
    tag = np.zeros(shape)
    if restart:
        time = end if backward else start
        tag = load_restart(time, output_folder, direction, grid)

    # What happened in each layer since the last output
    names = ["tagged", "found", "left", "lost", "gained"]
    totals = {name: np.zeros(shape) for name in names}
    progress = ProgressTracker(tag, grid, output_folder)

    interval_length = pd.Timedelta(input_frequency).total_seconds()
    fits = interval_length / ceil(interval_length / timestep)
    if fits < timestep:
        logger.info(
            f"Timestep shortened from {timestep} to {fits:g} seconds, so that a whole "
            f"number fits in the interval of the input ({input_frequency})"
        )

    # Go through the intervals of the input, and in each interval through equal timesteps
    intervals = get_intervals(start, end, input_frequency)
    last_time = start if backward else end
    last_output = end if backward else start
    for t0, t1 in reversed(intervals) if backward else intervals:
        interval = read_interval(
            t0, t1, input_folder, input_frequency, domain, periodic
        )
        if backward:
            interval = reverse(interval)

        n_steps = ceil((t1 - t0).total_seconds() / timestep)
        for step in split(interval, n_steps):
            step, wind_factor = limit_wind(step)
            step = limit_exchange(step, mixing)

            # Rain leaves both layers, evaporation enters the lower one. Or back in time,
            # the other way around
            rain, evaporation = to_layers(step)
            enters, leaves = (rain, evaporation) if backward else (evaporation, rain)

            # Only tag during the tagging period. The region can move
            time_start, time_end = step["time_start"], step["time_end"]
            middle = time_start + (time_end - time_start) / 2
            is_tagged = tagging_start <= middle <= tagging_end
            tagged = is_tagged * region_at(region, time_start) * enters

            # All that moves takes along the fraction that was tagged at the start
            # TODO: apply terms in successive steps instead of all at once?
            fraction = np.minimum(tag / step["water_start"], 1)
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
            left = edge * tag
            tag, lost, gained = make_it_fit(tag - left, step["water_end"])

            totals["tagged"] += tagged
            totals["found"] += found
            totals["left"] += left
            totals["lost"] += lost
            totals["gained"] += gained
            progress.check_wind_limit(wind_factor, time_start)

            is_output_time = time_end == round_cftime(
                time_end, output_frequency, "floor"
            )
            if is_output_time or time_end == last_time:
                progress.print_progress(time_end, totals, tag)
                write_output(
                    totals,
                    tag,
                    grid,
                    last_output,
                    time_end,
                    output_folder,
                    direction,
                    attributes,
                )
                last_output = time_end
                totals = {name: np.zeros(shape) for name in names}

    logger.info("Experiment complete.")
