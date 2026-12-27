from itertools import pairwise
from math import ceil

import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.utils.calendar import CfDateTime, round_cftime


def get_interval(t: CfDateTime, config: Config) -> tuple[CfDateTime, CfDateTime]:
    """Return the start and end of the interval of the input that contains time t."""
    freq = config.input_frequency
    return round_cftime(t, freq, "floor"), round_cftime(t, freq, "ceil")


def get_times(config: Config) -> list[CfDateTime]:
    """Return the start of each timestep and the end of the last one.

    Each interval of the input is divided into equal timesteps, that are at most as long
    as the timestep in the config: 480 seconds becomes 8 x 450 seconds in an hour. So a
    timestep never covers two intervals. That matters because rain and evaporation are
    averages over one interval, and the change in the states jumps from one to the next.

    They are in the order of the tracking, so backward tracking starts at the end date.
    """
    start, end = config.tracking_start_date, config.tracking_end_date
    freq = config.input_frequency
    first = round_cftime(start, freq, "floor")
    input_times = xr.date_range(first, end, freq=freq, use_cftime=True)
    edges = [start, *[t for t in input_times if start < t < end], end]

    times = [start]
    for t0, t1 in pairwise(edges):
        n_steps = ceil((t1 - t0) / pd.Timedelta(seconds=config.timestep))
        times += [t0 + (i + 1) * (t1 - t0) / n_steps for i in range(n_steps)]
    return times[::-1] if config.tracking_direction == "backward" else times
