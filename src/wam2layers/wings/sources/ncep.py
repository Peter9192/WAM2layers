"""The NCEP/NCAR reanalysis: another view on the same weather, from 1948 until now.

Another weather model and other observations than ERA5, on 2.5 degrees with 8 levels of humidity,
every 6 hours. It is old and coarse. That is what makes it a useful second opinion: where both
agree, the answer doesn't hang on ERA5. Read from NOAA's server (OPeNDAP), without an account.

NCEP-NCAR Reanalysis 1 data provided by the NOAA PSL, Boulder, Colorado, USA, from
https://psl.noaa.gov; cite Kalnay et al. (1996), doi:10.1175/1520-0477(1996)077<0437:TNYRP>2.0.CO;2.
"""

from functools import cache

import numpy as np
import pandas as pd
import xarray as xr

from ... import Recipe, open_atmosphere
from . import cut, regrid

URL = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis/{}.{}.nc"
LEVELS = {"shum": "pressure/shum", "uwnd": "pressure/uwnd", "vwnd": "pressure/vwnd"}
FLAT = {"pres": "surface/pres.sfc", "pr_wtr": "surface/pr_wtr.eatm"}
GROUND = {  # on another grid, with rows that aren't evenly spaced
    "q2m": "surface_gauss/shum.2m.gauss", "u10m": "surface_gauss/uwnd.10m.gauss",
    "v10m": "surface_gauss/vwnd.10m.gauss",
}  # fmt: skip
FLUXES = {"prate": "surface_gauss/prate.sfc.gauss", "lhtfl": "surface_gauss/lhtfl.sfc.gauss"}
SPELLING = {
    "Pascals": "Pa",
    "millibar": "hPa",
    "grams/kg": "g/kg",
    "Kg/m^2/s": "kg m-2 s-1",
    "kg/m^2": "kg m-2",
}

recipe = Recipe(
    q="shum", u="uwnd", v="vwnd", rain="prate", evaporation="lhtfl", surface_pressure="pres",
    surface=dict(q="q2m", u="u10m", v="v10m"), total_water="pr_wtr",
)  # fmt: skip


def atmosphere(start, stop, box=None):
    states = [read(n, path, start, stop, box) for n, path in (LEVELS | FLAT).items()]
    grid = states[0]
    ground = [read(n, path, start, stop, box, 5) for n, path in GROUND.items()]
    # A flux covers the 6 hours after its time: a forecast from that moment. See the tests.
    before = pd.Timestamp(start) - pd.Timedelta(hours=6)
    fluxes = [read(n, path, before, stop, box, 5) for n, path in FLUXES.items()]
    ground, fluxes = ([on_the_grid(x, grid) for x in part] for part in (ground, fluxes))
    for x in fluxes:
        begin = x.time.values
        x["time_bounds"] = (("time", "side"), np.stack([begin, begin + np.timedelta64(6, "h")], 1))
        x.time.attrs["bounds"] = "time_bounds"
    return open_atmosphere([*states, *ground, *fluxes], recipe)


@cache  # the server needs up to a minute to open a file
def year_of(path, year):
    return xr.open_dataset(URL.format(path, year))


def read(name, path, start, stop, box, margin=0):
    """One variable, as a dataset, with units that the reader knows."""
    parts = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(stop).year + 1):
        data = year_of(path, year)
        old = next(n for n in data.data_vars if not n.endswith("bnds"))
        part = data[old].sel(time=slice(start, stop))
        if part.sizes["time"]:
            parts.append(cut(part, box, margin).load())
    values = xr.concat(parts, "time") if len(parts) > 1 else parts[0]
    values = values.squeeze(drop=True).rename(lat="latitude", lon="longitude")
    for x in (values, *values.coords.values()):
        if (unit := x.attrs.get("units")) in SPELLING:
            x.attrs["units"] = SPELLING[unit]
    return values.to_dataset(name=name)


def on_the_grid(data, grid):
    """To the grid of the humidity. `cut` keeps the order of longitude: also across Greenwich."""
    name = next(iter(data.data_vars))
    lon = grid.longitude.values
    around = data[name].assign_coords(longitude=np.unwrap(data.longitude, period=360))
    return (
        regrid(around, grid.latitude, np.unwrap(lon, period=360))
        .assign_coords(longitude=lon)
        .to_dataset(name=name)
    )
