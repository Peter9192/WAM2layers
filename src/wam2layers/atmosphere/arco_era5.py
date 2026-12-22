"""ARCO-ERA5: ERA5 stored as one Zarr store in the cloud.

The numbers are the same as in ERA5 from the Climate Data Store, so `fix` is the one of
ERA5; only `fetch` differs. It gives the variables with their ERA5 short names.
"""

import datetime as pydt
from functools import cache

import xarray as xr

from wam2layers import __version__
from wam2layers.atmosphere.era5 import fix  # noqa: F401 (the same data as ERA5
from wam2layers.utils.calendar import CfDateTime

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

ATTRS = {
    "title": "ARCO-ERA5 data preprocessed for use in WAM2layers",
    "history": (
        f"created on {pydt.datetime.now(pydt.UTC):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}."
    ),
    "source": (
        "ARCO-ERA5: An Analysis-Ready Cloud-Optimized Reanalysis Dataset, "
        "https://github.com/google-research/arco-era5, "
        "ECMWF Reanalysis v5 (ERA5), "
        "www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5"
    ),
    "references": (
        "doi.org/10.5281/zenodo.7010594, "
        "doi.org/10.5194/esd-5-471-2014, "
        "https://ams.confex.com/ams/103ANNUAL/meetingapp.cgi/Paper/415842"
    ),
    "Conventions": "CF-1.6",
}

TO_ERA5 = {  # ARCO name -> ERA5 short name
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "specific_humidity": "q",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_pressure": "sp",
    "2m_dewpoint_temperature": "d2m",
    "total_column_water": "tcw",
    "total_precipitation": "tp",
    "evaporation": "e",
}


def fetch(time: CfDateTime, location: str | None, settings) -> xr.Dataset:
    """Read the ERA5 variables at one time from ARCO-ERA5, with their ERA5 names.

    Arguments:
        time: the time to read
        location: the URL of the Zarr store; by default the one of Google
        settings: the raw data settings (level_type, levels, calendar)
    """
    if settings.level_type != "pressure_levels":
        raise ValueError("ARCO-ERA5 has only pressure levels.")
    if settings.calendar != "proleptic_gregorian":
        raise ValueError("ARCO-ERA5 is on the 'proleptic_gregorian' calendar.")
    data = open_store(location or URL).sel(time=time)
    if settings.levels != "all":
        data = data.sel(level=settings.levels)
    return data.rename_vars(TO_ERA5).compute()


@cache
def open_store(url: str) -> xr.Dataset:
    """Open the variables that fix needs, for the times that ARCO-ERA5 has."""
    data = xr.open_zarr(
        url,
        chunks=None,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        storage_options={"token": "anon"},
    )[list(TO_ERA5)]
    return data.sel(
        time=slice(data.attrs["valid_time_start"], data.attrs["valid_time_stop"])
    )
