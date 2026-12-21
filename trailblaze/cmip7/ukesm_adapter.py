"""Preprocess cropped CMIP7 UKESM1-3-LL model-level data with WAM2layers, without changing the package.

Replaces wam2layers.preprocessing.cmip.get_input_data with a reader that
- puts u (lon-staggered) and v (lat-staggered, rho levels) on the theta-level mass grid,
- derives dp on theta levels hydrostatically from ps, ta and hus (UM uses hybrid height),
- uses daily-mean pr and hfls for every 6-hourly time of that day.
Usage: python -I ukesm_adapter.py <data_dir> <config.yaml>
"""

import sys
from functools import cache

import numpy as np
import xarray as xr

from wam2layers.preprocessing import cmip, shared

data_dir, config_file = sys.argv[1], sys.argv[2]
G, RD, LV = 9.80665, 287.05, 2.45e6
CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


@cache
def load(name):
    return xr.open_dataset(f"{data_dir}/{name}.nc", decode_times=CODER)


def get_input_data(t, config):
    hus = load("hus_tpt-al-hxy-u")
    ta = load("ta_tpt-al-hxy-u")
    ua = load("ua_tpt-al-hxy-u")
    va = load("va_tpt-al-hxy-u")
    q = hus.hus.sel(time=t)
    T = ta.ta.sel(time=t)
    ps = load("ps_tpt-u-hxy-u").ps.sel(time=t)
    grid = dict(lat=hus.lat, lon=hus.lon)
    # winds: horizontally to cell centres, vertically from rho to theta levels (by 'a' height)
    u = ua.ua.sel(time=t).interp(lon=hus.lon, kwargs={"fill_value": "extrapolate"})
    v = va.va.sel(time=t).interp(lat=hus.lat)
    u = u.interp(lev=hus.lev, kwargs={"fill_value": "extrapolate"})
    v = v.interp(lev=hus.lev, kwargs={"fill_value": "extrapolate"})
    # heights of theta-layer bounds: z = a + b * orog
    zb = hus.lev_bnds + hus.b_bnds * hus.orog  # (lev, bnds, lat, lon)
    dz = zb.isel(bnds=1) - zb.isel(bnds=0)  # thickness of each theta layer
    tv = T * (1 + 0.608 * q)
    # pressure at the layer bounds, from the surface up (hypsometric equation)
    logp = np.log(ps) - (G * dz / (RD * tv)).cumsum("lev")
    ptop = np.exp(logp)
    pbot = xr.concat(
        [
            ps.expand_dims(lev=[hus.lev[0].item()]),
            ptop.isel(lev=slice(None, -1)).assign_coords(lev=hus.lev[1:]),
        ],
        "lev",
    )
    dp = pbot - ptop
    ds = xr.Dataset({"q": q, "u": u, "v": v, "dp": dp}).drop_vars(
        ["time", "b", "orog", "lev_bnds", "b_bnds"], errors="ignore"
    )
    # model levels counting down to the surface: 1 = top
    n = ds.sizes["lev"]
    ds = ds.isel(lev=slice(None, None, -1)).assign_coords(lev=np.arange(1, n + 1))
    day = type(t)(t.year, t.month, t.day, 12, calendar="360_day")
    pr = load("pr_tavg-u-hxy-u").pr.sel(time=day, method="nearest")
    ev = load("hfls_tavg-u-hxy-u").hfls.sel(time=day, method="nearest") / LV
    ds["ps"] = ps.drop_vars("time")
    ds["precip"] = (np.maximum(pr, 0) - np.minimum(ev, 0)).drop_vars("time")
    ds["evap"] = np.maximum(ev, 0).drop_vars("time")
    ds = ds.rename(lat="latitude", lon="longitude", lev="level")
    ds = ds.drop_vars(
        [c for c in ds.coords if c not in ("latitude", "longitude", "level")]
    )
    return ds.assign_coords(time=t).transpose("level", "latitude", "longitude")


cmip.get_input_data = get_input_data
if __name__ == "__main__":
    shared.prep_experiment(config_file, "CMIP")
