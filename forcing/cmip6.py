# /// script
# dependencies = ["xarray", "dask", "netcdf4"]
# ///
"""Make forcing for WAM2layers from the output of a CMIP6 climate model.

    python forcing/cmip6.py 2010-05-01 2010-07-31 raw_data forcing_data

First collect the files of one model run in the folder raw_data, with these variables:

    6hrPlevPt: hus, ua, va, huss, uas, vas
    6hrLev:    ps
    3hr:       pr, hfls

To download them, search on https://esgf-node.ornl.gov/search. This writes one file per day to
the folder forcing_data. WAM2layers uses the calendar of the climate model.
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

LATENT_HEAT = 2.45e6  # of evaporation [J/kg], at about 20 degrees


def make_forcing(first_day, last_day, raw_folder, forcing_folder):
    cmip = open_raw_data(raw_folder).sel(time=slice(first_day, last_day))
    Path(forcing_folder).mkdir(parents=True, exist_ok=True)
    for day, times in cmip.time.groupby(cmip.time.dt.strftime("%Y-%m-%d")):
        print(day, flush=True)
        forcing = convert(cmip.sel(time=times).load())
        forcing.to_netcdf(
            f"{forcing_folder}/{day}_fluxes_storages.nc",
            unlimited_dims="time",  # stores each time separately, which is faster to read
            encoding={name: {"zlib": True} for name in forcing.data_vars},
        )


def convert(cmip):
    levels = xr.Dataset({"p": cmip.level, "q": cmip.hus, "u": cmip.ua, "v": cmip.va})
    surface = xr.Dataset({"p": cmip.ps, "q": cmip.huss, "u": cmip.uas, "v": cmip.vas})
    forcing = two_layers(levels, surface)

    # Both in kg/m2/s. Dew, which is negative evaporation, counts as precipitation.
    evap = cmip.hfls / LATENT_HEAT
    forcing["precip"] = np.maximum(cmip.pr, 0) + np.maximum(-evap, 0)
    forcing["evap"] = np.maximum(evap, 0)

    forcing.attrs["source"] = f"CMIP6, {cmip.attrs.get('further_info_url', 'unknown model')}"
    forcing["longitude"] = (forcing.longitude + 180) % 360 - 180
    return forcing.astype("float32").sortby(["longitude", "time"]).sortby("latitude", False)


def open_raw_data(folder):
    def read(name):
        data = xr.open_mfdataset(f"{folder}/{name}_*.nc", chunks={"time": 1})
        names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
        data = data.rename({k: v for k, v in names.items() if k in data.dims})
        return data[[name]].reset_coords(drop=True)

    states = [read(name) for name in ["hus", "ua", "va", "huss", "uas", "vas", "ps"]]
    # Averages over 3 hours, around 1:30, 4:30, and so on. Two together make the average over
    # the 6 hours before 6:00, 12:00, and so on.
    fluxes = [
        read(name).resample(time="6h", closed="right", label="right").mean()
        for name in ["pr", "hfls"]
    ]
    # Keep the times and levels that all variables have. Often, hus has more levels than ua.
    return xr.merge(states + fluxes, join="inner", compat="override", combine_attrs="override")


def two_layers(levels, surface):
    """Integrate humidity q and wind u, v on pressure levels p [Pa] to two layers.

    This function is the same in all scripts for data on pressure levels.
    """
    # The boundary between the layers, about 810 hPa over the sea. This is level 111 of ERA5.
    boundary = 0.72878581 * surface.p + 7438.803223
    layers = {"upper": (0, boundary), "lower": (boundary, surface.p)}

    # Go down from the top of the atmosphere, where there is no water, to the surface, and add
    # the water between each two levels. Levels below the surface become the surface, so that
    # there is no air between them.
    levels = levels.sortby("p")
    levels = [levels.isel(level=i, drop=True) for i in range(levels.sizes["level"])]
    forcing = dict.fromkeys(
        ["s_upper", "fx_upper", "fy_upper", "s_lower", "fx_lower", "fy_lower"], 0
    )
    above = levels[0].assign(p=0.0, q=0.0)
    for below in [*levels, surface]:
        below = below.where(below.p < surface.p, surface)
        thickness = (below.p - above.p).where(below.p > above.p, 1)  # prevent division by zero
        for layer, (p_top, p_bottom) in layers.items():
            # The part of this air that is in the layer, and the humidity and wind in its middle
            p_from, p_to = above.p.clip(p_top, p_bottom), below.p.clip(p_top, p_bottom)
            weight = ((p_from + p_to) / 2 - above.p) / thickness
            middle = above + weight * (below - above)
            water = middle.q * (p_to - p_from) / 9.80665  # kg/m2

            forcing[f"s_{layer}"] += water
            forcing[f"fx_{layer}"] += water * middle.u
            forcing[f"fy_{layer}"] += water * middle.v
        above = below
    return xr.Dataset(forcing)


if __name__ == "__main__":
    make_forcing(*sys.argv[1:])
