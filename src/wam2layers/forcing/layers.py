"""From levels to layers: the forcing data at one time, from the atmosphere data.

This is the same for every dataset: each level says which air it stands for (p_top,
p_bottom), so it only has to take the part of each level that is in each layer, and
sum the moisture and its fluxes.
"""

from itertools import pairwise

import numpy as np
import xarray as xr

from wam2layers.config import ForcingSettings
from wam2layers.conventions.bounds import add_bounds

G = 9.80665  # gravitational acceleration [m/s2]


def level_weights(atmosphere: xr.Dataset, layers: ForcingSettings, model_levels: bool):
    """The part of each level that is in each layer, from the bottom layer up.

    Two layers on model levels are split at a level (level_layer_boundary). Otherwise
    the boundaries are at a fraction of the surface pressure, and a level that crosses
    one is split by pressure, so that the layers change smoothly with the surface
    pressure.
    """
    top, bottom = atmosphere["p_top"], atmosphere["p_bottom"]
    if layers.layer_boundaries is None and model_levels:
        upper = atmosphere["level"] <= layers.level_layer_boundary
        return [~upper, upper]
    ps = atmosphere["ps"]
    if layers.layer_boundaries is None:
        boundaries = [
            layers.pressure_boundary_factor * ps + layers.pressure_boundary_offset
        ]
    else:
        boundaries = [b * ps for b in layers.layer_boundaries]
    edges = [ps, *boundaries, 0 * ps]
    dp = bottom - top
    return [
        (np.minimum(bottom, below) - np.maximum(top, above)).clip(0)
        / dp.where(dp > 0, 1)
        for below, above in pairwise(edges)
    ]


def to_layers(
    atmosphere: xr.Dataset, layers: ForcingSettings, model_levels: bool
) -> xr.Dataset:
    """Sum the moisture and its fluxes over the levels in each layer.

    Arguments:
        atmosphere: the data at one time, as a dataset's fix gives it
        layers: the layer settings, in forcing_data of the config
        model_levels: whether the levels are model levels (level_type)

    Returns:
        the moisture s in each layer, its eastward and northward fluxes fx and fy (or
        fx_east and fy_south through the sides of the cells, with face_fluxes), and
        precip and evap
    """
    moisture = atmosphere["q"] * (atmosphere["p_bottom"] - atmosphere["p_top"]) / G
    weights = level_weights(atmosphere, layers, model_levels)

    def layered(wind=1, side=lambda field: field):
        """Sum the moisture, or its flux, over the levels of each layer."""
        return xr.concat(
            [(side(wind) * side(moisture * w)).sum("level") for w in weights], "layer"
        )

    u, v = atmosphere["u"], atmosphere["v"]
    if layers.face_fluxes:
        # The wind and the moisture at the east and the south side of each cell, level
        # by level. The last column and row get the first; that is only used if the
        # grid is periodic.
        def east(field):
            return (field + field.roll(longitude=-1)) / 2

        def south(field):
            return (field + field.roll(latitude=-1)) / 2

        fluxes = {"fx_east": layered(u, east), "fy_south": layered(v, south)}
    else:
        fluxes = {"fx": layered(u), "fy": layered(v)}

    ds = xr.Dataset(
        {name: flux.assign_attrs(units="kg m-1 s-1") for name, flux in fluxes.items()}
        | {
            "s": layered().assign_attrs(units="kg m-2"),
            "evap": atmosphere["evap"],
            "precip": atmosphere["precip"],
        },
        attrs=atmosphere.attrs,
    )
    ds = ds.astype("float32").transpose("layer", ...)
    add_bounds(ds)
    return ds
