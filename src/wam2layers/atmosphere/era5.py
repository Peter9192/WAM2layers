"""ERA5, from netCDF files as the Climate Data Store gives them.

`fetch` reads the variables as they are stored, one file per variable and day (or any
other pattern); `fix` turns them into the variables that preprocessing takes. ARCO-ERA5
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
from wam2layers.atmosphere.utils import (
    accumulation_to_flux,
    calculate_humidity,
    logger,
    midpoints,
    pressure_level_edges,
    to_conventions,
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
G = 9.80665  # gravitational acceleration [m/s2]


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
    """Return the variables that preprocessing takes, from the ERA5 variables.

    - The pressure at the edges of each model level, from the surface pressure. On
      pressure levels, the air around each level, and the air near the surface from
      the dew point and the 10 m wind (see pressure_level_edges).
    - Precipitation and evaporation from accumulations in m to fluxes in kg m-2 s-1,
      both positive: dew (negative evaporation) counts as precipitation.
    - Negative humidity moved to the level below (see move_negative_moisture).
    - The humidity scaled to the total column water, if tcw is there: then the
      fluxes carry the cloud water too.
    """
    data = native[LEVEL_VARIABLES].assign(ps=native["sp"])
    if settings.level_type == "pressure_levels":
        data["qs"] = calculate_humidity(native["d2m"], native["sp"])  # kg kg-1
        data["us"], data["vs"] = native["u10"], native["v10"]
        data["level"] = data["level"] * 100  # hPa --> Pa
        data = pressure_level_edges(data)
    else:
        p_edge = model_level_edges(native["sp"], settings.levels)
        data["p_top"] = p_edge.isel(level=slice(None, -1)).assign_coords(
            level=data["level"]
        )
        data["p_bottom"] = p_edge.isel(level=slice(1, None)).assign_coords(
            level=data["level"]
        )
    data["precip"], data["evap"] = precip_and_evap(
        native["tp"], native["e"], settings.input_frequency
    )

    dp = data["p_bottom"] - data["p_top"]
    cwv = data["q"] * dp / G  # kg m-2
    cwv, moved = move_negative_moisture(cwv)
    if moved > 0:
        logger.debug(
            f"Moved {moved:.3g} kg m-2 of negative humidity to the level below, "
            f"summed over the grid ({moved / float(cwv.sum()):.2g} of all moisture)."
        )
    if "tcw" in native:
        correction = native["tcw"] / cwv.sum("level")
        logger.debug(
            "Total column water correction: ratio total column water / computed "
            f"integrated water vapour, mean over grid {correction.mean().item():.4f}"
        )
        cwv = correction * cwv
    data["q"] = (
        (cwv * G / dp.where(dp > 0)).fillna(data["q"]).transpose(*data["q"].dims)
    )
    return to_conventions(data)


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


def model_level_edges(sp, levels):
    """The pressure at the edges of (a subset of) the ERA5 model levels, from the top."""
    a, b = get_edges(levels)
    if levels == "all":
        levels = np.arange(1, len(a))
    # The edges get the level below them, and the top edge a dummy level -1
    coords = {"level": np.insert(levels, 0, -1)}
    return xr.DataArray(a, coords=coords) + xr.DataArray(b, coords=coords) * sp
