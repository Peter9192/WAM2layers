"""ERA5 from Google's public cloud, without an account. Needs `pip install wam2layers[arco]`.

- `atmosphere`: every 6 hours on a grid of 1.5 degrees with 13 pressure levels, and hourly
  rain and evaporation (WeatherBench 2, 1959 to 10 January 2023). Two weeks of the whole globe are
  some hundreds of MB.
- `full`: the original hourly ERA5 at 0.25 degrees with 37 pressure levels (ARCO-ERA5). Each
  hour of humidity or wind comes as one piece of the whole globe, about 150 MB in memory, so
  a small area costs as much as the globe. Fine for a few hours; for more, run it in the cloud.

Contains modified Copernicus Climate Change Service information; cite Hersbach et al. (2020),
doi:10.1002/qj.3803, and Rasp et al. (2024), doi:10.1029/2023MS004019.
"""

from dataclasses import replace

import pandas as pd
import xarray as xr

from ... import open_atmosphere, recipes
from . import cut

COARSE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-{}h-240x121_equiangular_with_poles_conservative.zarr"
FULL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
STATES = {
    "specific_humidity": "q", "u_component_of_wind": "u", "v_component_of_wind": "v",
    "surface_pressure": "sp", "total_column_water": "tcw",
    "10m_u_component_of_wind": "u10", "10m_v_component_of_wind": "v10",
}  # fmt: skip
DEW_POINT = {"2m_dewpoint_temperature": "d2m"}  # empty in the store with 6-hourly data
FLUXES = {"total_precipitation": "tp", "mean_surface_latent_heat_flux": "mslhf"}
FULL_FLUXES = {"total_precipitation": "tp", "evaporation": "e"}

# Like ERA5 from the Climate Data Store, but evaporation comes as heat. Downward is positive.
recipe = replace(
    recipes.era5, evaporation=lambda data: (-data.mslhf).assign_attrs(data.mslhf.attrs)
)


def atmosphere(start, stop, box=None):
    """The states every 6 hours, and the rain and evaporation of each hour in between."""
    states = read(COARSE.format(6), STATES, start, stop, box)
    states = states.merge(read(COARSE.format(1), DEW_POINT, start, stop, box).sel(time=states.time))
    first = pd.Timestamp(start) - pd.Timedelta(hours=5)  # what falls before the first state
    fluxes = read(COARSE.format(1), FLUXES, first, stop, box)
    return open_atmosphere([states, hourly(fluxes)], recipe)


def full(start, stop, box):
    """The original data. For at most some hours, see above."""
    from zarr import config

    with config.set({"async.concurrency": 1}):  # one piece in memory at a time
        data = read(FULL, STATES | DEW_POINT | FULL_FLUXES, start, stop, box)
    return open_atmosphere(data, recipes.era5)


def read(url, names, start, stop, box):
    data = xr.open_zarr(url, chunks=None, storage_options={"token": "anon"})[list(names)]
    data = data.rename(names).sel(time=slice(start, stop))
    data = data.assign_coords({n: data[n].round(4) for n in ("latitude", "longitude")})
    data = cut(data, box).load()
    if "level" in data.coords:
        data.level.attrs["units"] = "hPa"  # one store has no unit, the other "Hectopascal(hPa)"
    return data


def hourly(fluxes):
    """Say that each value covers the hour before its time: the states have other times."""
    ends = fluxes.time.values
    bounds = xr.DataArray(
        [[t - pd.Timedelta(hours=1), t] for t in pd.DatetimeIndex(ends)], dims=("time", "side")
    )
    fluxes = fluxes.assign(time_bounds=bounds.assign_coords(time=ends).astype("datetime64[ns]"))
    fluxes.time.attrs["bounds"] = "time_bounds"
    return fluxes


def land(box=None):
    """The part of each cell that is land, for coastlines in a figure."""
    data = xr.open_zarr(COARSE.format(6), chunks=None, storage_options={"token": "anon"})
    return cut(data.land_sea_mask, box).load().transpose("latitude", "longitude")


def sea_level_pressure(start, stop, box=None):
    """In Pa, every 6 hours, to find a storm."""
    names = {"mean_sea_level_pressure": "pressure"}
    return read(COARSE.format(6), names, start, stop, box).pressure.transpose(
        "time", "latitude", "longitude"
    )
