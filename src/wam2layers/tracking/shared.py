import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import BoundingBox, Config
from wam2layers.tracking.core import Interval, limit, reverse
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import get_cell_sizes


def get_times(config: Config) -> list[CfDateTime]:
    """Return the start of each timestep and the end of the last one.

    They are in the order of the tracking, so backward tracking starts at the end date.
    """
    start, end = config.tracking_start_date, config.tracking_end_date
    dt = pd.Timedelta(seconds=config.timestep)
    n_steps = (end - start) // dt
    if config.tracking_direction == "backward":
        return [end - i * dt for i in range(n_steps + 1)]
    return [start + i * dt for i in range(n_steps + 1)]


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


def get_step(
    F: xr.Dataset, S0: xr.Dataset, S1: xr.Dataset, seconds: float, config: Config
) -> Interval:
    """Return the input for one timestep in kg per grid cell, in the direction of the tracking.

    Arguments:
        F: fluxes, halfway the timestep
        S0, S1: states at the start and end of the timestep (always forward looking)
        seconds: length of the timestep
    """
    area, dy, dx = get_cell_sizes(F)
    step = {
        "start": both_layers(S0, "s_{}") * area,
        "end": both_layers(S1, "s_{}") * area,
        "eastward": both_layers(F, "fx_{}") * dy * seconds,
        "northward": both_layers(F, "fy_{}") * dx * seconds,
        "downward": 0,  # not known yet, see below
        "rain": F["precip"].values * area * seconds,
        "evaporation": F["evap"].values * area * seconds,
    }
    if config.tracking_direction == "backward":
        step = limit(reverse(step), config.kvf)
        forward = reverse(step)
    else:
        step = limit(step, config.kvf)
        forward = step

    # The vertical flux follows from the balance of the water that moves with the limited flux.
    # With everything in kg per grid cell, all sizes are 1
    fz, _ = calculate_fz(
        forward["eastward"],
        forward["northward"],
        forward["rain"],
        forward["evaporation"],
        forward["start"],
        forward["end"],
        area=1,
        dy=1,
        dx=1,
        dt=1,
        periodic_x=config.periodic_boundary,
    )
    # It is unknown at the edges, but there we remove the tracked water anyway
    downward = np.nan_to_num(fz)
    if config.tracking_direction == "backward":
        downward = -downward
    limited = limit(step | {"downward": downward}, config.kvf)
    return step | {"downward": limited["downward"]}
