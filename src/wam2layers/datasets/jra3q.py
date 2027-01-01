"""Download JRA-3Q data on model levels, and prepare it for WAM2layers.

JRA-3Q is the reanalysis of the Japan Meteorological Agency. NCAR (USA) has a copy on a server
that gives us only the part that we need, without an account: https://gdex.ucar.edu/datasets/d640000.

What we need to know about it:
- Wind, humidity and surface pressure are values at one time, every 6 hours.
- Rain and evaporation are averages over an hour, in kg m-2 s-1. Their time is the start of that
  hour. NCAR doesn't write that down, but the first hour of a month has 00:00, and the rain of 13
  and 14 July 2021 is most like that of ERA5 if we read it this way.
- Evaporation is positive, and negative values are dew.
- The levels follow the terrain. The first one is at the surface.
"""

import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.downloading import log_download, read_downloads, save
from wam2layers.provenance import add_dates, describe_step, join_history
from wam2layers.utils.grid import ensure_longitude_range, in_box, select_domain

SERVER = "https://tds.gdex.ucar.edu/thredds"
FILE = "JRA-3Q_%Y-%m-%d.nc"
INTERVAL = pd.Timedelta("6h")  # between two times in the data
BOUNDARY = 0.72878581, 7438.803223  # between the layers: factor of surface pressure, Pa
VARIABLES = {  # the folder and the name on the server
    "q": ("anl_mdl", "spfh-hyb-an-gauss"),
    "u": ("anl_mdl", "ugrd-hyb-an-gauss"),
    "v": ("anl_mdl", "vgrd-hyb-an-gauss"),
    "sp": ("anl_surf", "pres-sfc-an-gauss"),
    "tp": ("fcst_phy2m", "tprate1have-sfc-fc-gauss"),
    "e": ("fcst_phy2m", "evarate1have-sfc-fc-gauss"),
}
CREDIT = {
    "source": "JRA-3Q, https://jra.kishou.go.jp/JRA-3Q/index_en.html",
    "references": (
        "JRA-3Q: https://doi.org/10.2151/jmsj.2024-004 (paper), "
        "https://doi.org/10.5065/AVTZ-1H78 (data), {accessed}"
    ),
    "license": (
        "CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/: not for "
        "commercial use, and what you make from it needs the same licence"
    ),
    "acknowledgement": (
        "This work uses JRA-3Q reanalysis data from the Japan Meteorological Agency."
    ),
}


def download(start, end, box, folder):
    """Download what we need of JRA-3Q for a box, with a file for each day.

    You don't need an account. A day takes a few minutes. Files that are there already are
    skipped.

    Args:
        start, end: such as 2021-07-01 and 2021-07-15. We download whole days
        box: west, south, east and north
        folder: where to put the files
    """
    settings = dict(locals())
    days = pd.date_range(start[:10], end[:10])
    days = [day for day in days if not Path(folder, f"{day:{FILE}}").exists()]
    if not days:
        return
    log_download(folder, "jra3q.download", **settings)
    opened = {}  # that takes long, and the files have several days
    for day in days:
        variables = {}
        for name, (group, variable) in VARIABLES.items():
            url = find_file(group, variable, day)
            if url not in opened:
                opened[url] = xr.open_dataset(url)
            data = opened[url].sel(time=f"{day:%Y-%m-%d}")
            data = data.rename(lat="latitude", lon="longitude")
            variables[name] = read_box(data[variable], box)
        # Rain and evaporation have more times than the others, so they get their own
        for name in ["tp", "e"]:
            variables[name] = variables[name].rename(time="hour")
        levels = opened[find_file(*VARIABLES["q"], day)]
        for name in ["a", "b"]:  # the pressure at the edges is a + b * surface pressure
            variables[name] = levels[f"{name}_hybrid_half_level"].drop_vars(
                "hybrid_half_level"
            )
        save(xr.Dataset(variables), Path(folder, f"{day:{FILE}}"))


def read_box(data, box):
    """Return the part of the data on the server that is in a box.

    Its longitudes go from 0 to 360, so the box can be in two pieces. We ask for blocks instead of
    loose columns, because each of those would be a request to the server.
    """
    grid = {"latitude": data.latitude, "longitude": (data.longitude + 180) % 360 - 180}
    rows, columns = (np.flatnonzero(inside) for inside in in_box(grid, box))
    pieces = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    data = data.isel(latitude=slice(rows[0], rows[-1] + 1))
    blocks = [data.isel(longitude=slice(x[0], x[-1] + 1)).load() for x in pieces]
    return ensure_longitude_range(xr.concat(blocks, "longitude"))


def find_file(group, variable, day):
    """Return the address of the file that has a variable for a day. Files have 5 days or more."""
    catalog = f"{SERVER}/catalog/files/d640000/{group}/{day:%Y%m}/catalog.xml"
    with urllib.request.urlopen(catalog) as page:
        names = re.findall(r'urlPath="([^"]*)"', page.read().decode())
    for name in names:  # such as [...].spfh-hyb-an-gauss.2021071100_2021071518.nc
        first, last = name.split(".")[-2].split("_")
        if f".{variable}." in name and first[:8] <= f"{day:%Y%m%d}" <= last[:8]:
            return f"{SERVER}/dodsC/{name}"
    raise FileNotFoundError(f"No {variable} for {day:%Y-%m-%d} in {catalog}")


def read(file, box=None):
    """Return a day on the original levels, with our units, and rain and evaporation apart."""
    data = select_domain(xr.open_dataset(file), box)
    on_levels = data[["q", "u", "v", "sp"]].rename(hybrid_level="level").load()
    edges = data.a + data.b * data.sp  # from the surface upward
    edges = edges.rename(hybrid_half_level="level")
    on_levels["top"] = edges.isel(level=slice(1, None))
    on_levels["bottom"] = edges.isel(level=slice(None, -1))

    # Negative evaporation is dew, which we add to the rain
    surface = data[["tp", "e"]].rename(hour="time").load()
    precip = surface.tp.clip(min=0) - surface.e.clip(max=0)
    return on_levels, xr.Dataset({"precip": precip, "evap": surface.e.clip(min=0)})


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    factor, offset = boundary
    boundary = factor * on_levels.sp + offset
    return wamprep.levels_to_layers(
        on_levels, on_levels.top, on_levels.bottom, boundary
    )


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def preprocess(start, end, box, folder, *, boundary=BOUNDARY):
    """Return the water in two layers and everything that moves it, as input for the tracking.

    There is no liquid water and ice in it, only water vapour.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15T06:00
        box: west, south, east and north. Or None, for everything in the files
        folder: with the files of `download`
        boundary: between the layers, as a factor of the surface pressure, plus an offset in Pa
    """
    settings = dict(locals())
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days, surface = [], []
    for day in pd.date_range(start.floor("D"), end):
        on_levels, rain_and_evaporation = read(Path(folder, f"{day:{FILE}}"), box)
        days.append(integrate(on_levels, boundary).sel(time=slice(start, end)))
        surface.append(rain_and_evaporation.sel(time=slice(start, end)))

    layers = average_transport(xr.concat(days, "time"))
    # The average of the 6 hours before each time. The hours have the time of their start
    surface = xr.concat(surface, "time").resample(time=INTERVAL, label="right").mean()
    layers = layers.assign(surface.reindex(time=layers.time))
    wam_input = wamprep.close_balance(layers)

    downloads = read_downloads(folder)
    wam_input = wamprep.apply_conventions(
        wam_input,
        title="JRA-3Q data on model levels",
        credit=add_dates(CREDIT, downloads),
        history=join_history(downloads, describe_step("jra3q.preprocess", **settings)),
    )
    wamprep.check_input(wam_input, box)
    return wam_input
