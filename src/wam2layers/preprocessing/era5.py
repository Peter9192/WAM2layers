"""What is specific to ERA5, for each of the scripts that use it."""

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.logging import log_once

logger = logging.getLogger(__name__)

# One file per variable per day, as our download scripts make them
FILES = "ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
ALL_MODEL_LEVELS = tuple(range(1, 138))


def open_files(
    names: list[str],
    time: CfDateTime,
    files: str,
    levtype: str = "",
    optional: list[str] | None = None,
) -> xr.Dataset:
    """Return variables at one time, each from its own file, with the names of ERA5."""
    data = xr.Dataset()
    for name in names:
        file = files.format(
            year=time.year,
            month=time.month,
            day=time.day,
            hour=time.hour,
            minute=time.minute,
            levtype=levtype,
            variable=name,
        )
        try:
            data[name] = open_file(file).sel(time=time)
        except FileNotFoundError:
            if name not in (optional or []):
                raise
            log_once(logger, f"No files with '{name}' in the input; continuing without")
    return data


@lru_cache(maxsize=16)  # opening a file takes time, and it has all hours of a day
def open_file(file: str) -> xr.DataArray:
    """Open a file, with the names of the old and the new Climate Data Store."""
    data = xr.open_dataarray(file, use_cftime=True)
    names = {
        "valid_time": "time",
        "model_level": "level",
        "pressure_level": "level",
        "lev": "level",
    }
    return data.rename({old: new for old, new in names.items() if old in data.coords})


def specific_humidity(dewpoint: xr.DataArray, pressure: xr.DataArray) -> xr.DataArray:
    """Calculate the specific humidity [kg kg-1] from the dew point [K] and pressure [Pa].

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


def level_thickness(ps: xr.DataArray, levels: tuple[int, ...]) -> xr.DataArray:
    """Return the difference in pressure between the top and bottom of each level [Pa]."""
    a, b = get_edges(levels)
    # The first edge gets a dummy level, that disappears again when taking the difference
    coords = {"level": [-1, *levels]}
    p_edge = xr.DataArray(a, coords) + xr.DataArray(b, coords) * ps
    return p_edge.diff("level")


def get_edges(levels: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return the coefficients a and b at the edges of a subset of the levels.

    The edge between two levels is halfway, so that together they are the whole atmosphere.
    """
    a, b = load_era5_ab()
    if tuple(levels) == ALL_MODEL_LEVELS:
        return a, b

    index = np.array(levels) - 1  # level 1 is the first
    a_edge = midpoints(midpoints(a)[index])
    b_edge = midpoints(midpoints(b)[index])
    return np.array([a[0], *a_edge, a[-1]]), np.array([b[0], *b_edge, b[-1]])


def load_era5_ab() -> tuple[np.ndarray, np.ndarray]:
    """Load the coefficients a and b at the edges of all levels."""
    table = pd.read_csv(Path(__file__).parent / "tableERA5model_to_pressure.csv")
    return table["a [Pa]"].values, table["b"].values


def midpoints(x):
    """Linearly interpolate between the values of an array."""
    return (x[1:] + x[:-1]) / 2
