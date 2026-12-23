"""UKESM1-3-LL, a climate model of CMIP7, from the public archive (ESGF, at CEDA).

What a recipe with names can't say, and this module does:
- the winds are at the sides of the cells, and halfway between the levels of the humidity;
- the levels are heights, so the pressure follows from temperature and humidity;
- the names of the variables say how they were averaged, and the calendar has 360 days.

NOT TRIED WITH REAL DATA: a download of two days over Europe was stopped after ten minutes, without
a result. `combine` is tested with made-up files that have these names, grids and calendar.

Rain and evaporation are daily means, so every 6 hours of a day get the same amount. A climate
model has its own weather: compare climates with it, not events.
Data under CC BY 4.0; cite the dataset as its files say (`further_info_url`).
"""

import json
from dataclasses import replace
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import xarray as xr

from ... import Recipe, open_atmosphere
from ...forcing import G
from . import cut

SEARCH = "https://api.stac.esgf.ceda.ac.uk/search"
RUN = dict(source_id="UKESM1-3-LL", experiment_id="esm-hist", variant_label="r3i1p1f1")
STATES = {
    "hus": "tpt-al-hxy-u",
    "ta": "tpt-al-hxy-u",
    "ua": "tpt-al-hxy-u",
    "va": "tpt-al-hxy-u",
    "ps": "tpt-u-hxy-u",
}
DAILY = {"pr": "tavg-u-hxy-u", "hfls": "tavg-u-hxy-u"}
GAS = 287.05  # of dry air, J kg-1 K-1

recipe = Recipe(q="hus", u="ua", v="va", rain="pr", evaporation="hfls", surface_pressure="ps")


def atmosphere(start, stop, box=None):
    """From the archive. Dates in its calendar of 360 days, such as 2021-07-12."""
    states = {n: read(n, STATES[n], "6hr", start, stop, box, 3) for n in STATES}
    daily = {n: read(n, DAILY[n], "day", start, stop, box, 3) for n in DAILY}
    return combine(states | daily, box)


def read(name, way, frequency, start, stop, box, margin):
    """A piece of one variable, with byte ranges: only the parts of the file that it needs."""
    file = xr.open_dataset(
        find(name, way, frequency, str(start)[:10], str(stop)[:10]) + "#mode=bytes",
        engine="netcdf4", decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )  # fmt: skip
    first, last = (like(t, file.time.values[0]) for t in (start, stop))
    if frequency == "day":  # labels are at noon; also take the day before
        first, last = (
            first.replace(hour=0) - (file.time.values[1] - file.time.values[0]),
            last.replace(hour=23),
        )
    file = file.sel(time=slice(first, last))
    bounds = [file.time.attrs.get("bounds", file.time.encoding.get("bounds"))]
    keep = [name, *(n for n in ("orog", "lev_bnds", "b_bnds", *bounds) if n in file.variables)]
    return cut(file[keep], box, margin).load()


def find(name, way, frequency, start, stop):
    """The address of the file with this variable and period, from the search service."""
    query = dict(RUN, variable_branded_name=f"{name}_{way}", frequency=frequency)
    query = " AND ".join(f"\"cmip7:{key}\"='{value}'" for key, value in query.items())
    query = {"collections": "CMIP7", "limit": "10", "filter-lang": "cql2-text", "filter": query}
    with urlopen(f"{SEARCH}?{urlencode(query)}", timeout=100) as answer:
        found = json.load(answer)["features"]
    begin, end = (t.replace("-", "") for t in (start, stop))
    for feature in found:
        for key, asset in feature["assets"].items():
            period = key.rsplit("_", 1)[-1].split(".")[0].split("-")
            if len(period) == 2 and period[0][:8] <= begin and end <= period[1][:8]:
                return asset["href"]
    raise FileNotFoundError(f"No {frequency} {name} from {start} to {stop} in one file of {RUN}")


def like(moment, example):
    moment = np.datetime64(moment).astype("datetime64[s]").item()
    return type(example)(moment.year, moment.month, moment.day, moment.hour)


def combine(files, box=None):
    """One atmosphere from the variables, each a dataset with its own grid."""
    q, t, ps = files["hus"].hus, files["ta"].ta, files["ps"].ps
    around = np.unwrap(q.lon, period=360)
    q, t, ps = (x.assign_coords(lon=around) for x in (q, t, ps))
    u, v = (files[n][n] for n in ("ua", "va"))
    u, v = (x.assign_coords(lon=near(np.unwrap(x.lon, period=360), around)) for x in (u, v))
    for name in ("lon", "lat", "lev"):
        u, v = (between(x, name, q[name].values) for x in (u, v))

    # The borders of the levels lie at a height of a + b * the height of the ground
    ground = files["hus"].orog.assign_coords(lon=around)
    height = files["hus"].lev_bnds + files["hus"].b_bnds * ground
    side = next(d for d in files["hus"].lev_bnds.dims if d != "lev")
    thick = height.isel({side: 1}) - height.isel({side: 0})
    # In a column at rest, the pressure falls with height as the weight of the air above
    fall = np.exp(-(G * thick / (GAS * t * (1 + 0.608 * q))).cumsum("lev"))
    top = ps * fall
    bottom = top.shift(lev=1).fillna(ps)
    q.attrs, u.attrs, v.attrs, ps.attrs = (files[n][n].attrs for n in ("hus", "ua", "va", "ps"))
    data = xr.Dataset({"hus": q, "ua": u, "va": v, "ps": ps, "top": top, "bottom": bottom})
    data = data.reset_coords(drop=True).assign_coords(lon=around)
    data = cut(data, box).isel(lev=slice(None, None, -1))  # from the top down, see WING.md
    names = dict(lat="latitude", lon="longitude", lev="level")
    ready = data[["top", "bottom"]].rename(names)
    ready = ready.assign_coords(longitude=(ready.longitude + 180) % 360 - 180)
    ready = ready.sortby("longitude").sortby("latitude", ascending=False)
    fluxes = [cut(files[n].assign_coords(lon=around), box) for n in ("pr", "hfls")]
    # `edges` gets only levels and surface pressure, but here the pressures need more
    known = replace(recipe, edges=lambda level, ps: (ready.top, ready.bottom))
    return open_atmosphere([data[["hus", "ua", "va", "ps"]], *fluxes], known)


def between(values, name, new):
    """Linear between the points of one coordinate, and in the same line just outside them."""
    old = values[name].values
    i = (np.searchsorted(old, new) - 1).clip(0, len(old) - 2)
    part = xr.DataArray((new - old[i]) / (old[i + 1] - old[i]), dims=name)
    low, high = (values.isel({name: k}).drop_vars(name) for k in (i, i + 1))
    return (low + part * (high - low)).assign_coords({name: new})


def near(x, example):
    """The same longitudes, on the same turn around the earth as the example."""
    return x + 360 * np.round((np.mean(example) - np.mean(x)) / 360)
