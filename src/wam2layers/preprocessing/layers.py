"""From many levels to the two layers of WAM2layers.

The data can be on model levels or pressure levels. Those differ in how to find the
thickness of each level, and the layer that it belongs to. After that, it's all the same.
"""

import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing.pressure_levels import (
    extend_pressurelevels,
    interp_dp_midpoints,
    mask_below_surface_data,
)

GRAVITY = 9.80665  # m s-2


def from_model_levels(data: xr.Dataset, config: Config) -> xr.Dataset:
    """Return u, v, q and the thickness dp [Pa] of each level, and the layer it is in."""
    levels = data[["u", "v", "q", "dp"]]
    return levels.assign(is_lower=levels["level"] > config.level_layer_boundary)


def from_pressure_levels(data: xr.Dataset, config: Config) -> xr.Dataset:
    """Return u, v, q and the thickness dp [Pa] of each level, and the layer it is in.

    Pressure levels are points and not layers. So first add points at the surface, at the
    top of the atmosphere and at the boundary between both layers, and then interpolate to
    the layers in between.
    """
    surface_data = data.drop_dims("level")
    levels, boundary = extend_pressurelevels(
        data[["u", "v", "q"]], surface_data, config
    )
    levels, dp = interp_dp_midpoints(levels)
    levels = mask_below_surface_data(levels, surface_data["ps"])
    is_upper = levels["p"] < boundary.broadcast_like(levels["p"])
    return levels.assign(dp=dp, is_lower=~is_upper)


def get_water(levels: xr.Dataset) -> xr.DataArray:
    """Return the water vapour in each level [kg m-2]."""
    return levels["q"] * levels["dp"] / GRAVITY


def correct_total_water(
    water: xr.DataArray, total: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Scale the water in each level, such that the sum is the total column water.

    That includes liquid water and ice, that are not in the humidity. They are divided over
    the levels in proportion to the water vapour. Also returns the correction factor.
    """
    correction = total / water.sum(dim="level")
    return correction * water, correction


def integrate(levels: xr.Dataset, water: xr.DataArray) -> xr.Dataset:
    """Integrate vertically over both layers.

    Returns the water in each layer (s, kg m-2), and how much of it moves eastward (fx) and
    northward (fy) with the wind [kg m-1 s-1].
    """
    fx = levels["u"] * water
    fy = levels["v"] * water
    layers = {"upper": ~levels["is_lower"], "lower": levels["is_lower"]}

    ds = xr.Dataset()
    for name, data in {"fx": fx, "fy": fy, "s": water}.items():
        for layer, is_in_layer in layers.items():
            ds[f"{name}_{layer}"] = data.where(is_in_layer).sum(dim="level")
    return ds
