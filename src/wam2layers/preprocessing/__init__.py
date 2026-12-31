"""Prepare data for the tracking."""

import logging

import numpy as np
import xarray as xr

from wam2layers.transport import calculate_fz
from wam2layers.utils.grid import get_cell_sizes, in_one_piece, is_global

logger = logging.getLogger(__name__)


def close_balance(layers: xr.Dataset) -> xr.Dataset:
    """Add the vertical flux, that follows from the water balance of both layers.

    Arguments:
        layers: s at each time, and averages over the interval that ends at that time: fx,
            fy, precip and evap.

    Returns:
        the same data, with fz (positive downward), residual (water that appears without a
        cause in the input) and time_bnds: the start and end of each interval
    """
    # The transport depends on the neighbours, also if a region is split in two in the data
    layers = in_one_piece(layers).transpose("layer", "time", "latitude", "longitude")
    area, dy, dx = get_cell_sizes(layers)
    times = layers.indexes["time"]
    step = times[1] - times[0]

    fz, residual = calculate_fz(
        layers.fx.values,
        layers.fy.values,
        layers.precip.values,
        layers.evap.values,
        s0=layers.s.shift(time=1).values,
        s1=layers.s.values,
        area=area,
        dy=dy,
        dx=dx,
        dt=step.total_seconds(),
        periodic_x=is_global(layers.longitude.values),
    )
    dims = layers.precip.dims
    bounds = np.stack([times - step, times], axis=1)
    return layers.assign(
        fz=(dims, fz), residual=(dims, residual), time_bnds=(("time", "bnds"), bounds)
    )
