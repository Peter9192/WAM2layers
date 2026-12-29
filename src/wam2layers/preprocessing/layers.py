"""From many levels to the two layers of WAM2layers, and the water balance of those layers.

The data can be on model levels or pressure levels. Those differ in how to find the
thickness of each level, and the layer that it belongs to. After that, it's all the same.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.preprocessing.pressure_levels import (
    extend_pressurelevels,
    interp_dp_midpoints,
    mask_below_surface_data,
)
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import get_grid_info, is_global
from wam2layers.utils.logging import log_once

logger = logging.getLogger(__name__)

GRAVITY = 9.80665  # m s-2


# TODO: check the names, dimensions and units below with a schema (see pandera in PLAN.md)
def from_model_levels(data: xr.Dataset, boundary: int) -> xr.Dataset:
    """Find the layer that each model level belongs to.

    Arguments:
        data: data on model levels, numbered from the top down:
            u, v: wind [m s-1]
            q: specific humidity [kg kg-1]
            dp: thickness of the level [Pa]
        boundary: number of the lowest level in the upper layer

    Returns:
        u, v, q and dp as above, and is_lower: whether the level is in the lower layer
    """
    levels = data[["u", "v", "q", "dp"]]
    return levels.assign(is_lower=levels["level"] > boundary)


def from_pressure_levels(data: xr.Dataset, boundary: xr.DataArray) -> xr.Dataset:
    """Find the thickness of each pressure level, and the layer that it belongs to.

    Pressure levels are points and not layers. So first add points at the surface, at the
    top of the atmosphere and at the boundary between both layers, and then interpolate to
    the layers in between.

    Arguments:
        data: data on pressure levels. The coordinate level is the pressure [Pa]
            u, v: wind [m s-1]
            q: specific humidity [kg kg-1]
            And at the surface:
            us, vs: wind [m s-1]
            qs: specific humidity [kg kg-1]
            ps: pressure [Pa]
        boundary: pressure at the boundary between both layers [Pa]

    Returns:
        u, v and q as above on the new levels, dp: their thickness [Pa], and is_lower:
        whether the level is in the lower layer
    """
    # TODO: this can be simpler, if each level stands for the air around it. See
    # pressure_level_edges in atmosphere/utils.py on the branch trailblaze
    surface = data[["us", "vs", "qs", "ps"]]
    levels = extend_pressurelevels(data[["u", "v", "q"]], surface, boundary)
    levels, dp = interp_dp_midpoints(levels)
    levels = mask_below_surface_data(levels, surface["ps"])
    is_upper = levels["p"] < boundary.broadcast_like(levels["p"])
    return levels.assign(dp=dp, is_lower=~is_upper)


def integrate(levels: xr.Dataset, water: xr.DataArray) -> xr.Dataset:
    """Integrate vertically over both layers.

    Returns the water in each layer (s, kg m-2), and how much of it moves eastward (fx) and
    northward (fy) with the wind [kg m-1 s-1].
    """
    layer = xr.Variable("layer", ["lower", "upper"])
    in_layers = [levels["is_lower"], ~levels["is_lower"]]

    def add_up(data):
        return xr.concat([data.where(i).sum(dim="level") for i in in_layers], dim=layer)

    return xr.Dataset(
        {
            "s": add_up(water),
            "fx": add_up(levels["u"] * water),
            "fy": add_up(levels["v"] * water),
        }
    )


def unknown(after: xr.Dataset, time: CfDateTime) -> xr.Dataset:
    """Return missing values for the start of an interval, if there is no input.

    At the very start of the data the transport is unknown, because it is an average between
    two times. But we still need the water at that time to start tracking.
    """
    logger.warning(
        f"No input data before {time}, so the transport in the interval that ends then is "
        f"missing. You can track from {time}."
    )
    return after * np.nan


def vertical_flux(
    before: xr.Dataset,
    after: xr.Dataset,
    fx: xr.DataArray,
    fy: xr.DataArray,
    interval: pd.Timedelta,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculate the vertical flux from the water balance of both layers.

    Arguments:
        before, after: datasets at the start and end of the interval, with the water in both
            layers (s, kg m-2). After also has precip and evap [kg m-2 s-1], averages over
            the interval
        fx, fy: average transport eastward and northward in both layers [kg m-1 s-1]
        interval: time between before and after

    Returns:
        fz: average flux from the upper to the lower layer [kg m-2 s-1]
        residual: water that appears, or vanishes if negative, without a cause in the input
            [kg m-2 s-1]. See calculate_fz
    """
    area, dy, dx = get_grid_info(after)
    fz, residual = calculate_fz(
        fx.values,
        fy.values,
        after["precip"].values,
        after["evap"].values,
        before["s"].values,
        after["s"].values,
        area=area[:, None],
        dy=dy,
        dx=dx,
        dt=interval.total_seconds(),
        periodic_x=is_global(after["longitude"].values),
    )
    return after["precip"].copy(data=fz), after["precip"].copy(data=residual)


def report_balance(file: Path, frequency: str) -> None:
    """Log how much water appears and vanishes in a file, without a cause in the input."""
    with xr.open_dataset(file, use_cftime=True) as ds:
        residual, precip = ds["residual"].load(), ds["precip"].load()
        area, _, _ = get_grid_info(ds)
    known = residual.notnull()  # not at the edges, or at the very first time
    if not known.any():
        return

    weights = xr.DataArray(area, coords={"latitude": residual["latitude"]})
    seconds = pd.Timedelta(frequency).total_seconds()
    terms = [residual.clip(min=0), -residual.clip(max=0), precip.where(known)]
    appears, vanishes, rain = [
        float(term.weighted(weights).mean()) * seconds for term in terms
    ]
    log_once(
        logger,
        "Water balance: water appears in some columns and vanishes in others, without "
        "wind, rain or evaporation in the input to explain it. This residual is "
        "divided over both layers in proportion to their water, by the vertical flux.",
        level=logging.INFO,
    )
    logger.info(
        f"Water balance of {file.name[:10]}, average over the domain in mm per "
        f"{frequency}: {appears:.3g} appears, {vanishes:.3g} vanishes, "
        f"net {appears - vanishes:+.3g}. For comparison: {rain:.3g} rain"
    )
