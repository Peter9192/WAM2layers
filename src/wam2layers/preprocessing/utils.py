"""Generic functions useful for preprocessing various input datasets."""

from functools import lru_cache

import numpy as np
import pandas as pd
import xarray as xr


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


def add_bounds(ds: xr.Dataset) -> None:
    """Infer the lat and lon bounds and add to the dataset (in-place)."""
    lats = ds["latitude"].to_numpy()
    lons = ds["longitude"].to_numpy()
    res_lat = np.median((np.diff(lats)))  # infer resolution
    res_lon = np.median((np.diff(lons)))

    ds["latitude_bnds"] = (
        ("latitude", "bnds"),
        np.array((lats - res_lat / 2, lats + res_lat / 2)).T,
    )
    ds["longitude_bnds"] = (
        ("longitude", "bnds"),
        np.array((lons - res_lon / 2, lons + res_lon / 2)).T,
    )


def midpoints(x):
    """Linearly interpolate between the values of an array."""
    return (x[1:] + x[:-1]) / 2


@lru_cache(10)
def log_once(logger, msg: str):
    """Keep track of 10 different messages and then warn again.

    Adapted from: https://stackoverflow.com/a/66062313"""
    logger.info(msg)
