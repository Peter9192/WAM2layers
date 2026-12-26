import pandas as pd
import xarray as xr

from wam2layers.config import BoundingBox, Config
from wam2layers.utils.calendar import CfDateTime


def get_times(config: Config) -> list[CfDateTime]:
    """Return the start of each timestep and the end of the last one.

    They are in the order of the tracking, so backward tracking starts at the end date.
    """
    dt = pd.Timedelta(seconds=config.timestep)
    n_steps = (config.tracking_end_date - config.tracking_start_date) // dt
    if config.tracking_direction == "backward":
        return [config.tracking_end_date - i * dt for i in range(n_steps + 1)]
    return [config.tracking_start_date + i * dt for i in range(n_steps + 1)]


def initialize_tagging_region(bbox: BoundingBox, lat, lon):
    """Build a new xr.DataArray with ones inside and zeros outside bbox."""
    lat_in_bbox = (bbox.south <= lat) & (lat <= bbox.north)
    unrolled_lon_in_bbox = (bbox.west <= lon) & (lon <= bbox.east)
    rolled_lon_in_bbox = (bbox.west <= lon) | (lon <= bbox.east)
    rolled_domain = bbox.west > bbox.east
    lon_in_bbox = rolled_lon_in_bbox if rolled_domain else unrolled_lon_in_bbox
    tagging_region = xr.where((lat_in_bbox & lon_in_bbox), 1, 0).values
    return tagging_region
