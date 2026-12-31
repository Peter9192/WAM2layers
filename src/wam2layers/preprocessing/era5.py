"""Loading ERA5 data for preprocessing."""

import datetime as pydt
from functools import lru_cache

import numpy as np
import xarray as xr

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.preprocessing import logger
from wam2layers.preprocessing.utils import (
    accumulation_to_flux,
    calculate_humidity,
    log_once,
)
from wam2layers.utils.calendar import CfDateTime

PREPROCESS_ATTRS = {
    "title": "ERA5 data preprocessed for use in WAM2layers",
    "history": (
        f"created on {pydt.datetime.now(pydt.UTC):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}."
    ),
    "source": (
        "ECMWF Reanalysis v5 (ERA5), "
        "www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"
    ),
    "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
    "Conventions": "CF-1.6",
}


def get_input_data(datetime: CfDateTime, config: Config):
    """Get the preprocessing input data for ERA5."""
    data = xr.Dataset()
    data["q"] = load_data("q", datetime, config)  # in kg kg-1
    data["u"] = load_data("u", datetime, config)  # in m/s
    data["v"] = load_data("v", datetime, config)  # in m/s
    data["ps"] = load_data("sp", datetime, config)  # in Pa
    d2m = load_data("d2m", datetime, config)  # Dew point in K
    data["qs"] = calculate_humidity(d2m, data["ps"])  # kg kg-1
    data["us"] = load_data("u10", datetime, config)  # in m/s
    data["vs"] = load_data("v10", datetime, config)  # in m/s

    data["precip"], data["evap"] = preprocess_precip_and_evap(datetime, config)
    try:
        data["tcw"] = load_data("tcw", datetime, config)
    except FileNotFoundError:
        log_once(
            logger,
            "Total column water input data not available; using water vapour only",
        )

    data["level"] = data["level"] * 100  # hPa --> Pa
    data["level"].attrs.update(units="Pa")

    return data, PREPROCESS_ATTRS


@lru_cache(maxsize=16)  # Cache this function: small speedup as file access is reduced
def open_da(filepath) -> xr.DataArray:
    """Cached open dataarray function.

    This function is accessed every time step. By caching the result we reduce the
    number of times the files need to be accessed, making the preprocessing slightly
    more efficient.
    """
    da = xr.open_dataarray(filepath, use_cftime=True)

    # Rename new-cds to old cds netCDF4 names
    if "valid_time" in da.coords and "time" not in da.coords:
        da = da.rename({"valid_time": "time"})
    if "model_level" in da.coords and "level" not in da.coords:
        da = da.rename({"model_level": "level"})
    if "pressure_level" in da.coords and "level" not in da.coords:
        da = da.rename({"pressure_level": "level"})

    return da


def load_data(variable: str, datetime: CfDateTime, config: Config) -> xr.DataArray:
    """Load data for given variable and date."""
    template = config.filename_template

    # If it's a 4d variable, we need to set the level type
    if variable in ["u", "v", "q"]:
        prefix = "_pl"
    # If it's a 3d variable we do not need to set the level type
    else:
        prefix = ""

    # Load data
    filepath = template.format(
        year=datetime.year,
        month=datetime.month,
        day=datetime.day,
        hour=datetime.hour,
        minute=datetime.minute,
        levtype=prefix,
        variable=variable,
    )
    da = open_da(filepath).sel(time=datetime)

    if "lev" in da.coords:
        da = da.rename(lev="level")

    # If it's 4d data we want to select a subset of the levels
    if variable in ["u", "v", "q"] and isinstance(config.levels, list):
        return da.sel(level=config.levels)

    return da


def preprocess_precip_and_evap(
    datetime: CfDateTime, config: Config
) -> tuple[xr.DataArray, xr.DataArray]:
    """Load and pre-process precipitation and evaporation."""
    # All incoming units are accumulations (in m) since previous time step
    evap = load_data("e", datetime, config)
    precip = load_data("tp", datetime, config)  # total precipitation

    # Transfer negative (originally positive) values of evap to precip
    precip = np.maximum(precip, 0) + np.maximum(evap, 0)

    # Change sign convention to all positive,
    evap = np.abs(np.minimum(evap, 0))

    precip = accumulation_to_flux(precip, input_frequency=config.input_frequency)
    evap = accumulation_to_flux(evap, input_frequency=config.input_frequency)
    return precip, evap
