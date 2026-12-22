"""CMIP6, from netCDF files as ESGF gives them.

Only pressure levels, from these MIP tables: 6hrPlevPt (hus, huss, ua, uas, va, vas),
6hrLev (ps) and 3hr (pr, hfls).
"""

import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.atmosphere.utils import pressure_level_edges, to_conventions
from wam2layers.utils.calendar import CfDateTime, get_calendar_type

ATTRS = {"title": "CMIP6 data preprocessed for use in WAM2layers"}

VARIABLES = ["hus", "ua", "va", "ps", "huss", "uas", "vas", "pr", "hfls"]
THREE_HOURLY = ("pr", "hfls")
LATENT_HEAT = 2.45e6  # J/kg (at ~20 degC, ranges from 2.5 (0 degC) to 2.4 (50 degC)
# 1.91846e6*((temp/(temp-33.91))**2)


def fetch(time: CfDateTime, location: str, settings) -> xr.Dataset:
    """Read the CMIP variables at one time, with their CMIP names.

    The 3-hourly fluxes are averaged to the 6-hourly times: two 3-hour means, centred
    at 1:30 and 4:30, together stand for 6:00 (the model's convention is that a flux
    at a time is the mean over the period before it).

    Arguments:
        time: the time to read
        location: the file name pattern, with {variable}; may contain wildcards for
            a variable that is split over several files in time
        settings: the raw data settings (calendar)
    """
    native = {}
    for var in VARIABLES:
        data = open_var(files(location, var), var, settings.calendar)
        if var in THREE_HOURLY:
            data = resample_3hr_var(data)
        native[var] = data.sel(time=time)
    # only the levels that all variables have
    native = xr.merge(native.values(), join="inner", compat="override")
    return native.rename(lat="latitude", lon="longitude", plev="level")


def fix(native: xr.Dataset, settings) -> xr.Dataset:
    """Return the variables that preprocessing takes, from the CMIP variables.

    The air around each pressure level (see pressure_level_edges). Evaporation from
    the latent heat flux; negative evaporation (dew) counts as precipitation.
    """
    data = native.rename(
        hus="q", ua="u", va="v", huss="qs", uas="us", vas="vs", pr="precip"
    )
    evap = data["hfls"] / LATENT_HEAT
    data = data.drop_vars("hfls")
    data["precip"] = np.maximum(data["precip"], 0) - np.minimum(evap, 0)
    data["evap"] = np.maximum(evap, 0)
    return to_conventions(pressure_level_edges(data))


def files(template: str, var: str) -> tuple[Path, ...]:
    pattern = Path(template.format(variable=var))
    return tuple(sorted(pattern.parent.glob(pattern.name)))


@cache  # Cache this function: keep output in memory for reuse
def open_var(files: tuple[Path], var: str, calendar: str) -> xr.DataArray:
    """Open a CMIP variable, which can be split over multiple files in time."""
    datasets = [
        xr.open_dataset(
            file,
            chunks={"time": 1, "latitude": -1, "longitude": -1},
            decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        )
        for file in files
    ]
    ds = xr.concat(datasets, dim="time") if len(datasets) > 1 else datasets[0]
    if (found := get_calendar_type(ds)) != calendar:
        warnings.warn(
            f"The data has calendar '{found}', but the configuration '{calendar}'. "
            "This can lead to unpredictable errors!"
        )
    return ds[var]


def resample_3hr_var(data: xr.DataArray) -> xr.DataArray:
    """Resample 3-hour flux variables to 6 hour intervals."""
    assert_correct_starttime(data)
    data = data.copy(deep=True)

    data["time"] = np.repeat(
        data["time"].isel(time=slice(None, None, 2)) + pd.Timedelta("4h30m"), repeats=2
    )

    return (data.isel(time=slice(0, None, 2)) + data.isel(time=slice(1, None, 2))) / 2


def assert_correct_starttime(data: xr.DataArray):
    if (data["time"][0].dt.hour, data["time"][0].dt.minute) != (1, 30):
        msg = (
            f"Incorrect start time for 3 hour variable '{data.name}'.\n"
            f"First time value should start at 01:30:00, but is {data['time'][0]}"
        )
        raise ValueError(msg)
