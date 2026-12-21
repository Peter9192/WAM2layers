"""ERA5, from netCDF files as the Climate Data Store gives them.

`fetch` reads the variables as they are stored, one file per variable and day (or any
other pattern); `fix` turns them into the variables that `integrate` takes. ARCO-ERA5
(`arco_era5.py`) is the same data stored differently: it has its own `fetch`, and uses
this `fix`.
"""

import datetime as pydt
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.datasets.utils import (
    accumulation_to_flux,
    calculate_humidity,
    logger,
    midpoints,
)
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.monitoring import log_once

ATTRS = {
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

LEVEL_VARIABLES = ["q", "u", "v"]


def variables(settings) -> list[str]:
    """The ERA5 variables that fix needs (tcw is optional)."""
    surface = ["sp", "e", "tp"]
    if settings.level_type == "pressure_levels":
        surface += ["d2m", "u10", "v10"]
    return LEVEL_VARIABLES + surface


def fetch(time: CfDateTime, location: str, settings) -> xr.Dataset:
    """Read the ERA5 variables at one time, with their ERA5 names.

    Arguments:
        time: the time to read
        location: the file name pattern, such as
            ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc
        settings: the raw data settings (level_type, levels)
    """
    native = xr.Dataset(
        {
            name: load_data(name, time, location, settings)
            for name in variables(settings)
        }
    )
    try:
        native["tcw"] = load_data("tcw", time, location, settings)
    except FileNotFoundError:
        log_once(logger, "Total column water not available; using water vapour only.")
    return native


def fix(native: xr.Dataset, settings) -> xr.Dataset:
    """Return the variables that integrate takes, from the ERA5 variables.

    - The humidity at the surface from the dew point (pressure levels only).
    - The pressure difference over each model level from the surface pressure.
    - Precipitation and evaporation from accumulations in m to fluxes in kg m-2 s-1,
      both positive: dew (negative evaporation) counts as precipitation.
    """
    data = native[LEVEL_VARIABLES].assign(ps=native["sp"])
    if settings.level_type == "pressure_levels":
        data["qs"] = calculate_humidity(native["d2m"], native["sp"])  # kg kg-1
        data["us"], data["vs"] = native["u10"], native["v10"]
        data["level"] = data["level"] * 100  # hPa --> Pa
        data["level"].attrs.update(units="Pa")
    if settings.level_type == "model_levels":
        data["dp"] = get_dp_modellevels(native["sp"], settings.levels)
    data["precip"], data["evap"] = precip_and_evap(
        native["tp"], native["e"], settings.input_frequency
    )
    if "tcw" in native:
        data["tcw"] = native["tcw"]
    return data


@lru_cache(maxsize=16)  # Cache this function: small speedup as file access is reduced
def open_da(filepath) -> xr.DataArray:
    """Open a file with one variable, with the names of the old CDS."""
    da = xr.open_dataarray(
        filepath, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)
    )
    if "valid_time" in da.coords and "time" not in da.coords:
        da = da.rename({"valid_time": "time"})
    for name in ["model_level", "pressure_level", "lev"]:
        if name in da.coords and "level" not in da.coords:
            da = da.rename({name: "level"})
    return da


def load_data(
    variable: str, datetime: CfDateTime, template: str, settings
) -> xr.DataArray:
    """Load one variable at one time."""
    prefix = ""  # level variables have the level type in the file name
    if variable in LEVEL_VARIABLES:
        prefix = "_ml" if settings.level_type == "model_levels" else "_pl"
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
    if variable in LEVEL_VARIABLES and isinstance(settings.levels, list):
        return da.sel(level=settings.levels)
    return da


def precip_and_evap(
    tp: xr.DataArray, e: xr.DataArray, input_frequency: str
) -> tuple[xr.DataArray, xr.DataArray]:
    """Return precipitation and evaporation as positive fluxes.

    ERA5 gives accumulations in m since the previous time, with evaporation negative
    and dew positive.
    """
    precip = np.maximum(tp, 0) + np.maximum(e, 0)
    evap = np.abs(np.minimum(e, 0))
    return (
        accumulation_to_flux(precip, input_frequency=input_frequency),
        accumulation_to_flux(evap, input_frequency=input_frequency),
    )


def load_era5_ab():
    """Load a and b coefficients."""
    table = Path(__file__).parent / "tableERA5model_to_pressure.csv"
    df = pd.read_csv(table)
    a = df["a [Pa]"].values
    b = df.b.values
    return a, b


def get_edges(era5_modellevels):
    """Get the values of a and b at the edges of a subset of ERA5 modellevels."""
    a, b = load_era5_ab()

    if era5_modellevels == "all":
        return a, b

    # With python indexing starting at 0 and 137 full levels,
    # count from 0-136 instead of 1-137.
    era5_modellevels = [i - 1 for i in era5_modellevels]

    # Calculate the values of a and be at midpoints and extract levels
    a_full = midpoints(a)[era5_modellevels]
    b_full = midpoints(b)[era5_modellevels]

    # Calculate the values of a and b at the edges *between* these levels
    a_edge = midpoints(a_full)
    b_edge = midpoints(b_full)

    # Reinsert the original outer edges
    a_edge = np.block([a[0], a_edge, a[-1]])
    b_edge = np.block([b[0], b_edge, b[-1]])

    return a_edge, b_edge


def get_dp_modellevels(sp, levels):
    """Calculate pressure jump over subset of era5 modellevels."""
    a, b = get_edges(levels)
    if levels == "all":
        levels = np.arange(1, len(a))

    # Use dummy level -1 to avoid collision with existing levels
    # first coord will be discarded anyway on taking the diff below.
    a = xr.DataArray(a, coords={"level": np.insert(levels, 0, -1)})
    b = xr.DataArray(b, coords={"level": np.insert(levels, 0, -1)})

    p_edge = a + b * sp

    # Calculate the difference between the pressure levels
    dp = p_edge.diff("level")  # in Pa

    return dp
