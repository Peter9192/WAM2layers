from math import ceil

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import BoundingBox, Config
from wam2layers.tracking.core import Interval, limit, reverse
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime, cut_period
from wam2layers.utils.grid import get_cell_sizes


def get_times(config: Config) -> list[CfDateTime]:
    """Return the start of each timestep and the end of the last one.

    Each interval of the input is divided into equal timesteps, that are at most as long as
    the timestep in the config: 480 seconds becomes 8 x 450 seconds in an hour. So a timestep
    never covers two intervals, with other rain and evaporation in each.

    They are in the order of the tracking, so backward tracking starts at the end date.
    """
    start, end = config.tracking_start_date, config.tracking_end_date
    times = [start]
    for t0, t1 in cut_period(start, end, config.input_frequency):
        n_steps = ceil((t1 - t0) / pd.Timedelta(seconds=config.timestep))
        times += [t0 + (i + 1) * (t1 - t0) / n_steps for i in range(n_steps)]
    return times[::-1] if config.tracking_direction == "backward" else times


def initialize_tagging_region(bbox: BoundingBox, lat, lon):
    """Build a new xr.DataArray with ones inside and zeros outside bbox."""
    lat_in_bbox = (bbox.south <= lat) & (lat <= bbox.north)
    unrolled_lon_in_bbox = (bbox.west <= lon) & (lon <= bbox.east)
    rolled_lon_in_bbox = (bbox.west <= lon) | (lon <= bbox.east)
    rolled_domain = bbox.west > bbox.east
    lon_in_bbox = rolled_lon_in_bbox if rolled_domain else unrolled_lon_in_bbox
    tagging_region = xr.where((lat_in_bbox & lon_in_bbox), 1, 0).values
    return tagging_region


def both_layers(ds: xr.Dataset, name: str) -> np.ndarray:
    """Return a variable that has a name per layer, such as "fx_{}". The lower layer first."""
    return np.stack([ds[name.format(layer)].values for layer in ["lower", "upper"]])


def get_vertical_flux(
    F: xr.Dataset, S0: xr.Dataset, S1: xr.Dataset, seconds: float, config: Config
) -> np.ndarray:
    """Return the average vertical flux in one interval of the input [kg m-2 s-1].

    It is positive downward, and doesn't depend on the direction of the tracking.

    Arguments:
        F: average fluxes in the interval
        S0, S1: states at the start and end of the interval
        seconds: length of the interval
    """
    area, dy, dx = get_cell_sizes(F)
    fz, _ = calculate_fz(
        both_layers(F, "fx_{}"),
        both_layers(F, "fy_{}"),
        F["precip"].values,
        F["evap"].values,
        both_layers(S0, "s_{}"),
        both_layers(S1, "s_{}"),
        area=area,
        dy=dy,
        dx=dx,
        dt=seconds,
        periodic_x=config.periodic_boundary,
    )
    # It is unknown at the edges, but there we remove the tracked water anyway
    return np.nan_to_num(fz)


def get_step(
    F: xr.Dataset,
    fz: np.ndarray,
    S0: xr.Dataset,
    S1: xr.Dataset,
    seconds: float,
    config: Config,
) -> Interval:
    """Return the input for one timestep in kg per grid cell, in the direction of the tracking.

    Arguments:
        F: average fluxes in the interval of the input
        fz: average vertical flux in the interval of the input
        S0, S1: states at the start and end of the timestep (always forward looking)
        seconds: length of the timestep
    """
    area, dy, dx = get_cell_sizes(F)
    step = {
        "start": both_layers(S0, "s_{}") * area,
        "end": both_layers(S1, "s_{}") * area,
        "eastward": both_layers(F, "fx_{}") * dy * seconds,
        "northward": both_layers(F, "fy_{}") * dx * seconds,
        "downward": fz * area * seconds,
        "rain": F["precip"].values * area * seconds,
        "evaporation": F["evap"].values * area * seconds,
    }
    if config.tracking_direction == "backward":
        step = reverse(step)
    return limit(step, config.kvf)
