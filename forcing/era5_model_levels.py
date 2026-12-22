# /// script
# dependencies = ["xarray", "netcdf4", "pandas", "cdsapi"]
# ///
"""Make forcing for WAM2layers from ERA5 on model levels.

    python forcing/era5_model_levels.py 2021-07-01 2021-07-15 raw_data forcing_data

This downloads the ERA5 data that is not in the folder raw_data yet, and writes one file per
day to the folder forcing_data. The names of the folders can contain a date: with
"era5/%Y/%m" every month has its own folder.

Downloading needs an account: https://cds.climate.copernicus.eu/how-to-api
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Settings for the download
AREA = [60, -50, 30, 30]  # north, west, south, east
GRID = [0.25, 0.25]  # degrees

# A selection of the 137 levels, and the last one that belongs to the upper layer. For the
# pressure at each level, see era5_model_levels.csv.
LEVELS = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120, 123, 125, 128, *range(130, 138)]
LAST_UPPER_LEVEL = 111

LEVEL_VARIABLES = {"ml_u": 131, "ml_v": 132, "ml_q": 133}
SURFACE_VARIABLES = {
    "tp": "total_precipitation",
    "e": "evaporation",
    "sp": "surface_pressure",
    "tcw": "total_column_water",  # leave this out if you don't have it
}


def make_forcing(first_day, last_day, raw_folder, forcing_folder):
    for day in pd.date_range(first_day, last_day):
        print(day.date(), flush=True)
        raw, output = Path(day.strftime(raw_folder)), Path(day.strftime(forcing_folder))
        output.mkdir(parents=True, exist_ok=True)
        era5 = open_or_download(day, raw)
        # One hour at a time, because the entire globe doesn't fit in memory
        hours = range(era5.sizes["time"])
        forcing = xr.concat([two_layers(era5.isel(time=[i]).load()) for i in hours], "time")
        forcing.to_netcdf(
            output / f"{day:%Y-%m-%d}_fluxes_storages.nc",
            unlimited_dims="time",  # stores each time separately, which is faster to read
            encoding={name: {"zlib": True} for name in forcing.data_vars},
        )


def two_layers(era5):
    """Integrate the model levels to two layers."""
    # Water in the air around each level [kg/m2], from specific humidity [kg/kg]
    water = era5.q * pressure_thickness(era5.sp) / 9.80665
    upper = era5.level <= LAST_UPPER_LEVEL

    forcing = xr.Dataset()
    for layer, mask in {"upper": upper, "lower": ~upper}.items():
        forcing[f"s_{layer}"] = water.where(mask).sum("level")
        forcing[f"fx_{layer}"] = (water * era5.u).where(mask).sum("level")
        forcing[f"fy_{layer}"] = (water * era5.v).where(mask).sum("level")

    # The humidity is only water vapour. Include clouds, and correct for the skipped levels.
    if "tcw" in era5:
        forcing = forcing * era5.tcw / (forcing.s_upper + forcing.s_lower)

    # From m per hour to kg/m2/s. Evaporation is negative in ERA5; dew counts as precipitation.
    evap = -era5.e * 1000 / 3600
    forcing["precip"] = np.maximum(era5.tp * 1000 / 3600, 0) + np.maximum(-evap, 0)
    forcing["evap"] = np.maximum(evap, 0)

    forcing.attrs["source"] = "ERA5 on model levels, https://doi.org/10.24381/cds.143582cf"
    forcing["longitude"] = (forcing.longitude + 180) % 360 - 180
    return forcing.astype("float32").sortby("longitude")


def pressure_thickness(surface_pressure):
    """Pressure difference over each level [Pa], with the edges halfway the chosen levels."""
    # The table has the pressure a + b * surface_pressure at the 138 edges of all levels
    table = pd.read_csv(Path(__file__).with_suffix(".csv"))
    a, b = table["a [Pa]"].values, table["b"].values

    def edges(x):
        centres = ((x[1:] + x[:-1]) / 2)[np.array(LEVELS) - 1]
        return np.array([x[0], *(centres[1:] + centres[:-1]) / 2, x[-1]])

    da = xr.DataArray(np.diff(edges(a)), coords={"level": LEVELS})
    db = xr.DataArray(np.diff(edges(b)), coords={"level": LEVELS})
    return da + db * surface_pressure


def open_or_download(day, folder):
    era5 = xr.Dataset()
    for name in [*LEVEL_VARIABLES, *SURFACE_VARIABLES]:
        file = folder / f"ERA5_{day:%Y-%m-%d}_{name}.nc"
        if not file.exists():
            download(day, name, file)
        data = xr.open_dataset(file)
        # Names of dimensions in files from before and after the CDS changed in 2024
        new_names = {"valid_time": "time", "model_level": "level"}
        data = data.rename({k: v for k, v in new_names.items() if k in data.dims})
        name = name.removeprefix("ml_")
        era5[name] = data[name].reset_coords(drop=True)
        if "level" in data.dims:
            era5[name] = data[name].sel(level=LEVELS)
    return era5


def download(day, name, file):
    import cdsapi  # here, so that you don't need it if you have the data already

    file.parent.mkdir(parents=True, exist_ok=True)
    request = {
        "date": f"{day:%Y-%m-%d}",
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": AREA,
        "grid": GRID,
        "format": "netcdf",
    }
    if name in SURFACE_VARIABLES:
        dataset = "reanalysis-era5-single-levels"
        request |= {"product_type": "reanalysis", "variable": SURFACE_VARIABLES[name]}
    else:
        dataset = "reanalysis-era5-complete"
        request |= {
            "class": "ea",
            "expver": "1",
            "stream": "oper",
            "type": "an",
            "levtype": "ml",
            "levelist": "/".join(map(str, LEVELS)),
            "param": LEVEL_VARIABLES[name],
        }
    cdsapi.Client().retrieve(dataset, request, str(file))


if __name__ == "__main__":
    make_forcing(*sys.argv[1:])
