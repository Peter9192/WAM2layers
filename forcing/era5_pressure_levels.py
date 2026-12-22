# /// script
# dependencies = ["xarray", "dask", "netcdf4", "pandas", "cdsapi"]
# ///
"""Make forcing for WAM2layers from ERA5 on pressure levels.

    python forcing/era5_pressure_levels.py 2021-07-01 2021-07-15 raw_data forcing_data

This downloads the ERA5 data that is not in the folder raw_data yet, and writes one file per
day to the folder forcing_data. The names of the folders can contain a date: with
"era5/%Y/%m" every month has its own folder.

Downloading needs an account: https://cds.climate.copernicus.eu/how-to-api
For a global domain, arco_era5.py does the same without an account.
"""

import sys
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

WORKERS = 4  # pieces to convert at the same time. Use less if you run out of memory.

# Settings for the download
AREA = [60, -50, 30, 30]  # north, west, south, east
GRID = [0.25, 0.25]  # degrees

LEVELS = [100, 200, 300, 400, 500, *range(550, 750, 50), *range(750, 1001, 25)]  # hPa

LEVEL_VARIABLES = {
    "pl_u": "u_component_of_wind",
    "pl_v": "v_component_of_wind",
    "pl_q": "specific_humidity",
}
SURFACE_VARIABLES = {
    "tp": "total_precipitation",
    "e": "evaporation",
    "sp": "surface_pressure",
    "tcw": "total_column_water",
    "d2m": "2m_dewpoint_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
}


def make_forcing(first_day, last_day, raw_folder, forcing_folder):
    dask.config.set(num_workers=WORKERS)
    for day in pd.date_range(first_day, last_day):
        print(day.date(), flush=True)
        raw, output = Path(day.strftime(raw_folder)), Path(day.strftime(forcing_folder))
        output.mkdir(parents=True, exist_ok=True)
        era5 = open_or_download(day, raw)
        hours = range(era5.sizes["time"])
        forcing = xr.concat([convert_hour(era5.isel(time=[hour])) for hour in hours], "time")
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
    surface = xr.Dataset(
        {
            "p": era5.sp,
            "q": specific_humidity(era5.d2m, era5.sp),
            "u": era5.u10,
            "v": era5.v10,
        }
    )
    era5["p"] = era5.level * 100.0  # from hPa to Pa
    forcing = two_layers(era5[["p", "q", "u", "v"]], surface)

    # The humidity is only water vapour. Include clouds, and correct for the skipped levels.
    forcing = forcing * era5.tcw / (forcing.s_upper + forcing.s_lower)

    # From m per hour to kg/m2/s. Evaporation is negative in ERA5; dew counts as precipitation.
    evap = -era5.e * 1000 / 3600
    forcing["precip"] = np.maximum(era5.tp * 1000 / 3600, 0) + np.maximum(-evap, 0)
    forcing["evap"] = np.maximum(evap, 0)

    forcing.attrs["source"] = "ERA5 on pressure levels, https://doi.org/10.24381/cds.bd0915c6"
    forcing["longitude"] = (forcing.longitude + 180) % 360 - 180
    return forcing.astype("float32").sortby("longitude")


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


def open_or_download(day, folder):
    era5 = xr.Dataset()
    for name in [*LEVEL_VARIABLES, *SURFACE_VARIABLES]:
        file = folder / f"ERA5_{day:%Y-%m-%d}_{name}.nc"
        if not file.exists():
            download(day, name, file)
        data = xr.open_dataset(file)
        # Names of dimensions in files from before and after the CDS changed in 2024
        new_names = {"valid_time": "time", "pressure_level": "level"}
        data = data.rename({k: v for k, v in new_names.items() if k in data.dims})
        name = name.removeprefix("pl_")
        era5[name] = data[name].reset_coords(drop=True)
    return era5


def download(day, name, file):
    import cdsapi  # here, so that you don't need it if you have the data already

    file.parent.mkdir(parents=True, exist_ok=True)
    request = {
        "product_type": "reanalysis",
        "date": f"{day:%Y-%m-%d}",
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": AREA,
        "grid": GRID,
        "format": "netcdf",
    }
    if name in SURFACE_VARIABLES:
        dataset = "reanalysis-era5-single-levels"
        request |= {"variable": SURFACE_VARIABLES[name]}
    else:
        dataset = "reanalysis-era5-pressure-levels"
        request |= {"variable": LEVEL_VARIABLES[name], "pressure_level": LEVELS}
    cdsapi.Client().retrieve(dataset, request, str(file))


if __name__ == "__main__":
    make_forcing(*sys.argv[1:])
