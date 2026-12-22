"""Helpers that several datasets use."""

import logging

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.utils.monitoring import log_once

logger = logging.getLogger(__name__)


def calculate_humidity(dewpoint, pressure):
    """
    Calculate the specific humidity from (surface) pressure and
    dew point temperature

    See further details at eq. 7.4 and 7.5 (Page 102) of:
    https://www.ecmwf.int/en/elibrary/20198-ifs-documentation-cy47r3-part-iv-physical-processes
    """
    Rd = 287.0597
    Rv = 461.5250
    a1 = 611.21
    a3 = 17.502
    a4 = 32.19
    t0 = 273.15

    # Calculation of saturation water vapour pressure from Teten's formula
    svp = a1 * np.exp(a3 * (dewpoint - t0) / (dewpoint - a4))

    # Specific humidity
    spec_hum = (Rd / Rv) * svp / (pressure - ((1 - Rd / Rv) * svp))

    return spec_hum


def accumulation_to_flux(data, input_frequency):
    """Convert precip and evap from accumulations to fluxes.

    Incoming data should have units of "m"

    Note: this does not currently modify the time labels. It can be argued
    that the times should be shifted. A good fix for this is welcome.
    """
    density = 1000  # [kg/m3]
    timestep = pd.Timedelta(input_frequency)
    nseconds = timestep.total_seconds()

    fluxdata = (density * data / nseconds).assign_attrs(units="kg m-2 s-1")

    # TODO: Adjust time points?
    # original_time = data.time
    # midpoint_time = original_time - timestep / 2
    # data["time"] = midpoint_time

    # Extrapolation introduces a small inconsistency at the last midnight...
    # data.interp(time=original_time, kwargs={"fill_value": "extrapolate"})
    return fluxdata


def midpoints(x):
    """Linearly interpolate between the values of an array."""
    return (x[1:] + x[:-1]) / 2


def pressure_level_edges(data: xr.Dataset) -> xr.Dataset:
    """Give each pressure level the air it stands for, and add the air at the surface.

    A pressure level stands for the air between the midpoints to the levels above and
    below it. Levels below the surface get no air (p_top = p_bottom = ps). The air
    between the lowest level and the surface is split halfway, and the lower half is
    an extra level (at pressure inf) with the values at the surface: qs, us, vs.
    Above the highest level, the humidity decreases to 0 at the top of the
    atmosphere; that adds as much as half the air up to that level, so the highest
    level reaches halfway up.

    Arguments:
        data: q, u, v on pressure levels in Pa; ps, and qs, us, vs at the surface

    Returns:
        the data without qs, us, vs, with p_top and p_bottom at each level
    """
    ps = data["ps"]
    levels = data[["q", "u", "v"]].sortby("level")  # from the top down
    p = levels["level"]
    below = np.minimum(p.shift(level=-1).fillna(np.inf), ps)  # next level, or surface
    bottom = (p + below) / 2
    top = bottom.shift(level=1).fillna(p[0] / 2)
    above = p < ps
    surface = xr.Dataset(
        {
            "q": data["qs"],
            "u": data["us"],
            "v": data["vs"],
            "p_top": bottom.where(above).max("level"),
            "p_bottom": ps,
        }
    ).expand_dims(level=[np.inf])
    levels = levels.assign(p_top=top.where(above, ps), p_bottom=bottom.where(above, ps))
    columns = xr.concat([levels, surface], "level", coords="minimal")
    return data.drop_vars(["q", "u", "v", "qs", "us", "vs", "level"]).assign(columns)


def to_conventions(data: xr.Dataset) -> xr.Dataset:
    """Return the data with longitude from -180 to 180, and latitude decreasing."""
    longitude = data["longitude"].values
    if (longitude > 180).any() or (longitude < 0).any():
        log_once(logger, "Shifting longitude values to a range of -180 to 180 degrees.")
        data = data.assign_coords(longitude=(data["longitude"] + 180) % 360 - 180)
        data = data.sortby("longitude")
    return data.sortby("latitude", ascending=False)
