# /// script
# dependencies = ["xarray", "dask", "netcdf4", "pandas", "zarr", "gcsfs"]
# ///
"""Make forcing for WAM2layers from ARCO-ERA5, the copy of ERA5 in the Google cloud.

    python forcing/arco_era5.py 2021-07-01 2021-07-15 forcing_data

You don't need an account, but this always reads the entire globe: about 11 GB per day. The
name of the folder can contain a date: with "era5/%Y/%m" every month has its own folder.
"""

import sys
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

WORKERS = 4  # pieces to convert at the same time. Use less if you run out of memory.
AREA = None  # part of the globe to keep: [north, west, south, east], or None for all

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

VARIABLES = [
    "specific_humidity",
    "u_component_of_wind",
    "v_component_of_wind",
    "surface_pressure",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_column_water",
    "total_precipitation",
    "evaporation",
]


def make_forcing(first_day, last_day, forcing_folder):
    dask.config.set(num_workers=WORKERS)
    # With chunks=None, dask doesn't prepare for all 273 variables since 1940. That saves
    # more than 9 GB of memory.
    era5 = xr.open_zarr(URL, storage_options={"token": "anon"}, chunks=None)[VARIABLES]
    for day in pd.date_range(first_day, last_day):
        print(day.date(), flush=True)
        output = Path(day.strftime(forcing_folder))
        output.mkdir(parents=True, exist_ok=True)
        hours = era5.time.sel(time=f"{day:%Y-%m-%d}").values
        forcing = xr.concat([convert_hour(era5.sel(time=[hour])) for hour in hours], "time")
        forcing.to_netcdf(
            output / f"{day:%Y-%m-%d}_fluxes_storages.nc",
            unlimited_dims="time",  # stores each time separately, which is faster to read
            encoding={name: {"zlib": True} for name in forcing.data_vars},
        )


def convert_hour(era5):
    """Convert one hour at a time, because an hour of the entire globe is large already."""
    era5 = era5.chunk().load()  # reads all variables at the same time
    # Without the small pieces, the intermediate results take several GB of memory
    return convert(era5.chunk(latitude=100)).load()


def convert(era5):
    levels = xr.Dataset(
        {
            "p": era5.level * 100.0,  # from hPa to Pa
            "q": era5.specific_humidity,
            "u": era5.u_component_of_wind,
            "v": era5.v_component_of_wind,
        }
    )
    surface = xr.Dataset(
        {
            "p": era5.surface_pressure,
            "q": specific_humidity(era5["2m_dewpoint_temperature"], era5.surface_pressure),
            "u": era5["10m_u_component_of_wind"],
            "v": era5["10m_v_component_of_wind"],
        }
    )
    forcing = two_layers(levels, surface)

    # The humidity is only water vapour. Include clouds, and correct for the skipped levels.
    forcing = forcing * era5.total_column_water / (forcing.s_upper + forcing.s_lower)

    # From m per hour to kg/m2/s. Evaporation is negative in ERA5; dew counts as precipitation.
    precip, evap = era5.total_precipitation * 1000 / 3600, -era5.evaporation * 1000 / 3600
    forcing["precip"] = np.maximum(precip, 0) + np.maximum(-evap, 0)
    forcing["evap"] = np.maximum(evap, 0)

    forcing.attrs["source"] = "ARCO-ERA5, https://github.com/google-research/arco-era5"
    forcing["longitude"] = (forcing.longitude + 180) % 360 - 180
    forcing = forcing.astype("float32").sortby("longitude")
    if AREA:
        north, west, south, east = AREA
        forcing = forcing.sel(latitude=slice(north, south), longitude=slice(west, east))
    return forcing


def specific_humidity(dewpoint, pressure):
    """From the dew point [K] and pressure [Pa], with Teten's formula.

    Eq. 7.4 and 7.5 of the IFS documentation, https://www.ecmwf.int/en/elibrary/20198
    """
    vapour_pressure = 611.21 * np.exp(17.502 * (dewpoint - 273.15) / (dewpoint - 32.19))
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    return ratio * vapour_pressure / (pressure - (1 - ratio) * vapour_pressure)


def two_layers(levels, surface):
    """Integrate humidity q and wind u, v on pressure levels p [Pa] to two layers.

    This function is the same in all scripts for data on pressure levels.
    """
    levels = levels.sortby("p").drop_vars("level")

    # Complete the column, from no water at the top of the atmosphere to the surface. Levels
    # below the surface become the surface, so that there is no air between them.
    top = levels.isel(level=0).assign(p=0.0, q=0.0)
    levels = levels.where(levels.p < surface.p, surface)
    column = xr.concat([top, levels, surface], "level", coords="minimal", compat="override")
    above, below = column.isel(level=slice(None, -1)), column.isel(level=slice(1, None))
    thickness = (below.p - above.p).where(below.p > above.p, 1)  # prevent division by zero

    # The boundary between the layers, about 810 hPa over the sea. This is level 111 of ERA5.
    boundary = 0.72878581 * surface.p + 7438.803223

    forcing = xr.Dataset()
    for layer, p_top, p_bottom in [("upper", 0, boundary), ("lower", boundary, surface.p)]:
        # The part of the air between each two levels that is in this layer
        p_from, p_to = above.p.clip(p_top, p_bottom), below.p.clip(p_top, p_bottom)
        # Humidity and wind in the middle of that part
        weight = ((p_from + p_to) / 2 - above.p) / thickness
        middle = above + weight * (below - above)
        water = middle.q * (p_to - p_from) / 9.80665  # kg/m2

        forcing[f"s_{layer}"] = water.sum("level")
        forcing[f"fx_{layer}"] = (water * middle.u).sum("level")
        forcing[f"fy_{layer}"] = (water * middle.v).sum("level")
    return forcing


if __name__ == "__main__":
    make_forcing(*sys.argv[1:])
