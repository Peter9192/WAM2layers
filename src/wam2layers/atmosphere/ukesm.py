"""UKESM1-3-LL (CMIP7) on model levels, from files as trailblaze/cmip7/fetch.py saves them.

A test of the design: the Unified Model has hybrid height levels and a C grid, so `fix`
does more than renaming. Experimental, see trailblaze/CMIP7.md.
"""

from functools import cache

import numpy as np
import xarray as xr

from wam2layers.atmosphere.utils import to_conventions
from wam2layers.utils.calendar import CfDateTime

ATTRS = {"title": "UKESM1-3-LL (CMIP7) data preprocessed for use in WAM2layers"}

G, RD, LATENT_HEAT = 9.80665, 287.05, 2.45e6
INSTANT = ["hus", "ta", "ua", "va"]  # 6-hourly, on model levels
DAILY = ["pr", "hfls"]
BRANDED = {  # CMIP7 branded variable names
    "hus": "hus_tpt-al-hxy-u",
    "ta": "ta_tpt-al-hxy-u",
    "ua": "ua_tpt-al-hxy-u",
    "va": "va_tpt-al-hxy-u",
    "ps": "ps_tpt-u-hxy-u",
    "pr": "pr_tavg-u-hxy-u",
    "hfls": "hfls_tavg-u-hxy-u",
}


@cache
def open_var(path: str) -> xr.Dataset:
    return xr.open_dataset(
        path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)
    )


def fetch(time: CfDateTime, location: str, settings) -> xr.Dataset:
    """Read the variables at one time, with their CMIP names, on their own grids.

    The daily means of rain and evaporation are used for each time of that day.

    Arguments:
        time: the time to read
        location: the file name pattern, with {variable} for the branded name
    """

    def var(name):
        return open_var(location.format(variable=BRANDED[name]))

    hus = var("hus")
    native = {name: var(name)[name].sel(time=time) for name in [*INSTANT, "ps"]}
    day = type(time)(time.year, time.month, time.day, 12, calendar=time.calendar)
    for name in DAILY:
        native[name] = var(name)[name].sel(time=day, method="nearest").drop_vars("time")
    # The winds are at the sides of the cells, and halfway between the levels of the
    # humidity (C grid, Charney-Phillips): give their coordinates their own names
    native["ua"] = native["ua"].rename(lon="lon_u", lev="lev_rho")
    native["va"] = native["va"].rename(lat="lat_v", lev="lev_rho")
    return xr.Dataset(native).assign(
        orog=hus.orog, lev_bnds=hus.lev_bnds, b_bnds=hus.b_bnds
    )


def fix(native: xr.Dataset, settings) -> xr.Dataset:
    """Return the variables that preprocessing takes, on the grid of the humidity.

    - The winds from the sides of the cells (C grid) to the centres, and from the rho
      levels to the theta levels of the humidity.
    - The pressure at the edges of each level from the surface pressure, the
      temperature and the humidity (the hypsometric equation), because the levels
      are at fixed heights above the surface, not at fixed pressures.
    - Model levels counted from the top, as in ERA5.
    """
    q, T, ps = native["hus"], native["ta"], native["ps"]
    to_q = {"kwargs": {"fill_value": "extrapolate"}}
    u = native["ua"].interp(lon_u=q.lon, lev_rho=q.lev, **to_q)
    v = native["va"].interp(lat_v=q.lat).interp(lev_rho=q.lev, **to_q)
    u, v = u.drop_vars(["lon_u", "lev_rho"]), v.drop_vars(["lat_v", "lev_rho"])

    # heights of the level bounds: z = a + b * orog
    zb = native["lev_bnds"] + native["b_bnds"] * native["orog"]
    dz = zb.isel(bnds=1) - zb.isel(bnds=0)
    tv = T * (1 + 0.608 * q)  # virtual temperature
    ptop = np.exp(np.log(ps) - (G * dz / (RD * tv)).cumsum("lev"))
    pbot = xr.concat(
        [
            ps.expand_dims(lev=[q.lev[0].item()]),
            ptop.isel(lev=slice(None, -1)).assign_coords(lev=q.lev[1:]),
        ],
        "lev",
    )
    ds = xr.Dataset({"q": q, "u": u, "v": v, "p_top": ptop, "p_bottom": pbot})
    n = ds.sizes["lev"]
    ds = ds.isel(lev=slice(None, None, -1)).assign_coords(lev=np.arange(1, n + 1))

    evap = native["hfls"] / LATENT_HEAT
    ds["ps"] = ps
    ds["precip"] = np.maximum(native["pr"], 0) - np.minimum(evap, 0)
    ds["evap"] = np.maximum(evap, 0)
    ds = ds.rename(lat="latitude", lon="longitude", lev="level")
    keep = ("latitude", "longitude", "level")
    ds = ds.drop_vars([c for c in ds.coords if c not in keep])
    return to_conventions(ds.transpose("level", "latitude", "longitude"))
