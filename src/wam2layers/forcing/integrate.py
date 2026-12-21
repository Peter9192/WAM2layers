"""Integrate the raw data vertically into layers: the forcing data at one time."""

import logging
from itertools import pairwise

import numpy as np
import xarray as xr

from wam2layers.config import ForcingSettings
from wam2layers.conventions.bounds import add_bounds

logger = logging.getLogger(__name__)


def slabs(level_data: xr.Dataset, surface_data: xr.Dataset) -> xr.Dataset:
    """Return q, u and v in each slab of air, and the pressure at its top and bottom.

    Model levels give the pressure difference over each level (dp), from the top down.
    A pressure level stands for the air between the midpoints to the levels above and
    below it. Levels below the surface get no thickness. The air between the lowest
    level and the surface is split halfway, and the lower half gets the values at the
    surface (qs, us, vs). Above the highest level, the humidity decreases to 0 at the
    top of the atmosphere; that adds as much as half the air up to that level, so the
    highest level reaches halfway up.
    """
    if "dp" in level_data:
        bottom = level_data["dp"].cumsum("level")
        return level_data.assign(top=bottom - level_data["dp"], bottom=bottom)

    ps = surface_data["ps"]
    levels = level_data.sortby("level")  # in Pa, from the top down
    p = levels["level"]
    below = np.minimum(p.shift(level=-1).fillna(np.inf), ps)  # next level, or surface
    bottom = (p + below) / 2
    top = bottom.shift(level=1).fillna(p[0] / 2)
    above = p < ps
    surface = xr.Dataset(
        {
            "q": surface_data["qs"],
            "u": surface_data["us"],
            "v": surface_data["vs"],
            "top": bottom.where(above).max("level"),
            "bottom": ps,
        }
    ).expand_dims(level=[np.inf])
    levels = levels.assign(top=top.where(above, ps), bottom=bottom.where(above, ps))
    return xr.concat([levels, surface], "level")


def move_negative_moisture(cwv: xr.DataArray) -> tuple[xr.DataArray, float]:
    """Move negative moisture in each column to the level below, keeping the total.

    Why: ERA5 has slightly negative humidity in a few places, mostly in the upper
    troposphere (in the Eiffel example, 0.02% of the cells at model level 80). Summed
    into two thick layers that cancels out, but with thin layers a layer can hold
    negative moisture. The tracking takes the tracked part of the moisture in a cell
    as tracked / total moisture; with a total that is negative or close to 0, that
    part becomes huge, and moving it creates moisture from nothing (with one layer per
    model level, 4.3% of the tracked moisture in four days; 0.3% after this fix).

    Going from the top down, a level with negative moisture is set to 0, and the
    deficit is taken from the level below. Whatever is left at the bottom is set to 0;
    that is the only part that changes the column total.

    Arguments:
        cwv: moisture in each level in kg/m2, with the levels from the top down

    Returns:
        the moisture without negative values, and the total moved in kg/m2
    """
    values = cwv.transpose("level", ...).values.copy()
    moved = 0.0
    for k in range(len(values) - 1):
        deficit = np.minimum(values[k], 0)
        values[k] -= deficit
        values[k + 1] += deficit
        moved -= deficit.sum()
    values[-1] = np.maximum(values[-1], 0)
    fixed = cwv.transpose("level", ...).copy(data=values).transpose(*cwv.dims)
    return fixed, moved


def integrate_layers(input_data: xr.Dataset, layers: ForcingSettings) -> xr.Dataset:
    """Integrate the raw data at one time vertically into layers.

    Arguments:
        input_data: the variables that a dataset's fix gives, see datasets/__init__.py
        layers: the layer settings, in forcing_data of the config. Without
            `layer_boundaries`, there are two layers, split at `level_layer_boundary`
            (model levels) or at the pressure given by `pressure_boundary_factor` and
            `pressure_boundary_offset`.

    Returns:
        Dataset with the states and the fluxes in each layer, rain and evaporation
    """
    input_data = shift_longitude(input_data)
    input_data = input_data.sortby("latitude", ascending=False)  # CMIP starts south
    surface_data = input_data.drop_dims("level")
    level_data = input_data.drop_vars(surface_data.data_vars)

    ps = surface_data["ps"]
    level_data = slabs(level_data, surface_data)
    top, bottom = level_data["top"], level_data["bottom"]
    dp = level_data.get("dp", bottom - top)  # model levels give it, without rounding

    # Calculate column water vapour
    g = 9.80665  # gravitational acceleration [m/s2]
    cwv = level_data["q"] * dp / g  # (kg/m2)
    cwv, moved = move_negative_moisture(cwv)
    if moved > 0:
        logger.debug(
            f"Moved {moved:.3g} kg m-2 of negative humidity to the level below, "
            f"summed over the grid ({moved / float(cwv.sum()):.2g} of all moisture)."
        )

    if "tcw" in surface_data:
        # Calculate column water instead of column water vapour
        correction = surface_data["tcw"] / cwv.sum(dim="level")
        cw = correction * cwv  # column water (kg/m2)
        logger.debug(
            "Total column water correction:\n"
            "    ratio total column water / computed integrated water vapour\n"
            f"    mean over grid for this timestep {correction.mean().item():.4f}"
        )
    else:  # Fluxes will be calculated based on the column water vapour
        cw = cwv

    # Which part of each level belongs to each layer, from the bottom up
    if layers.layer_boundaries is None and "dp" in input_data:
        upper = dp["level"] <= layers.level_layer_boundary
        weights = [~upper, upper]
    else:
        # The part of the pressure range of the level that is in the layer, so that the
        # layers change smoothly with the surface pressure
        if layers.layer_boundaries is None:
            factor, offset = (
                layers.pressure_boundary_factor,
                layers.pressure_boundary_offset,
            )
            boundaries = [factor * ps + offset]
        else:
            boundaries = [b * ps for b in layers.layer_boundaries]
        edges = [ps, *boundaries, 0 * ps]
        weights = [
            (np.minimum(bottom, below) - np.maximum(top, above)).clip(0)
            / dp.where(dp > 0, 1)
            for below, above in pairwise(edges)
        ]

    def integrate(wind=1, side=lambda field: field):
        """Sum the moisture, or the moisture flux, over the levels of each layer."""
        layers = [(side(wind) * side(cw * w)).sum("level") for w in weights]
        return xr.concat(layers, "layer")

    u, v = level_data["u"], level_data["v"]
    if layers.face_fluxes:
        # The wind and the moisture at the east and the south side of each cell, level
        # by level. The last column and row get the first; that is only used if the
        # grid is periodic.
        def east(field):
            return (field + field.roll(longitude=-1)) / 2

        def south(field):
            return (field + field.roll(latitude=-1)) / 2

        fluxes = {"fx_east": integrate(u, east), "fy_south": integrate(v, south)}
    else:
        fluxes = {"fx": integrate(u), "fy": integrate(v)}

    # The states, and the eastward and northward moisture fluxes
    ds = (
        xr.Dataset(
            {
                name: flux.assign_attrs(units="kg m-1 s-1")
                for name, flux in fluxes.items()
            }
            | {
                "s": integrate().assign_attrs(units="kg m-2"),
                "evap": surface_data["evap"],
                "precip": surface_data["precip"],
            }
        )
        .expand_dims("time")
        .astype("float32")
        .transpose("time", "layer", ...)
    )
    add_bounds(ds)

    ds.attrs.update(input_data.attrs)
    return ds


def shift_longitude(ds: xr.Dataset) -> xr.Dataset:
    """Return dataset with longitude shifted to ISO 6709 standard."""
    if (ds["longitude"].to_numpy() > 180).any() or (
        ds["longitude"].to_numpy() < 0
    ).any():
        logger.info("Shifting longitude values to a range of -180 to 180 degrees.")
        ds.coords["longitude"] = (ds.coords["longitude"] + 180) % 360 - 180
        return ds.sortby(ds.longitude)
    return ds
