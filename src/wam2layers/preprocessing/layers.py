"""From many levels to the two layers of WAM2layers.

The data can be on model levels or pressure levels. Those differ in how to find the
thickness of each level, and the layer that it belongs to. After that, it's all the same.
"""

import xarray as xr

from wam2layers.preprocessing.pressure_levels import (
    extend_pressurelevels,
    interp_dp_midpoints,
    mask_below_surface_data,
)

GRAVITY = 9.80665  # m s-2


# TODO: check the names, dimensions and units below with a schema (see pandera in PLAN.md)
def from_model_levels(levels: xr.Dataset, boundary: int) -> xr.Dataset:
    """Find the layer that each model level belongs to.

    Arguments:
        levels: data on model levels, numbered from the top down:
            u, v: wind [m s-1]
            q: specific humidity [kg kg-1]
            dp: thickness of the level [Pa]
        boundary: number of the lowest level in the upper layer

    Returns:
        u, v, q and dp as above, and is_lower: whether the level is in the lower layer
    """
    return levels.assign(is_lower=levels["level"] > boundary)


def from_pressure_levels(
    levels: xr.Dataset, surface: xr.Dataset, boundary: xr.DataArray
) -> xr.Dataset:
    """Find the thickness of each pressure level, and the layer that it belongs to.

    Pressure levels are points and not layers. So first add points at the surface, at the
    top of the atmosphere and at the boundary between both layers, and then interpolate to
    the layers in between.

    Arguments:
        levels: data on pressure levels. The coordinate level is the pressure [Pa]
            u, v: wind [m s-1]
            q: specific humidity [kg kg-1]
        surface: data at the surface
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
    levels = extend_pressurelevels(levels, surface, boundary)
    levels, dp = interp_dp_midpoints(levels)
    levels = mask_below_surface_data(levels, surface["ps"])
    is_upper = levels["p"] < boundary.broadcast_like(levels["p"])
    return levels.assign(dp=dp, is_lower=~is_upper)


def convert_to_kg_water(q: xr.DataArray, dp: xr.DataArray) -> xr.DataArray:
    """Convert specific humidity q [kg kg-1] to the water vapour in each level [kg m-2].

    The mass of the air in a level follows from its thickness dp [Pa].
    """
    return q * dp / GRAVITY


def correct_total_water(
    water: xr.DataArray, total: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Scale the water in each level, such that the sum is the total column water.

    That includes liquid water and ice, that are not in the humidity. They are divided over
    the levels in proportion to the water vapour. Also returns the correction factor.
    Both water and total are in kg m-2.
    """
    correction = total / water.sum(dim="level")
    return correction * water, correction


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
