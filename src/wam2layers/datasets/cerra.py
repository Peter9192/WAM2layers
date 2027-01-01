"""Download CERRA data on model levels, and prepare it for WAM2layers.

CERRA is the Copernicus regional reanalysis for Europe, with cells of 5.5 km. We use its own grid,
on a flat map (Lambert projection), so there is no regridding.

You need an account and a key: https://cds.climate.copernicus.eu/how-to-api. Accept the licence at
the bottom of this page: https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-model-levels

What we need to know about it:
- Wind, humidity and surface pressure are values at one time, every 3 hours.
- The wind is along the rows and columns of the grid, not to the east and north. The files say so
  (uvRelativeToGrid), and it is what the tracking needs. Compared with the wind of ERA5 it is
  turned by 5 to 10 degrees in the west of the box, and hardly in the middle, as the grid is.
- Rain and evaporation come from short forecasts, that start every 3 hours. We use the total of
  the first 3 hours, in kg m-2. Evaporation is negative.
- The levels follow the terrain, from the top of the atmosphere to the surface. Their pressure is
  a + b * surface pressure, with a and b from the files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.downloading import (
    log_download,
    read_downloads,
    retrieve_from_cds,
    save,
)
from wam2layers.provenance import add_dates, describe_step, join_history
from wam2layers.utils.grid import select_domain

FILE = "CERRA_%Y-%m-%d.nc"
# Close to the pressures of the levels that we use of ERA5. There are 106
LEVELS = [2, 14, 33, 51, 60, 65, 69, 75, 79, 84, 89]
LEVELS += [92, 94, 97, 99, 100, 101, 102, 103, 104, 105, 106]
PARTS = ["profiles", "pressure", "rain"]  # three requests for each day
INTERVAL = pd.Timedelta("3h")  # between two times in the data
BOUNDARY = 0.72878581, 7438.803223  # between the layers: factor of surface pressure, Pa
CREDIT = {
    "source": "CERRA, https://climate.copernicus.eu/copernicus-regional-reanalysis-europe-cerra",
    "references": (
        "CERRA: https://doi.org/10.1002/qj.4764 (paper), "
        "https://doi.org/10.24381/cds.7c27fd20 (model levels) and "
        "https://doi.org/10.24381/cds.622a565a (single levels), {accessed}"
    ),
    "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
    "acknowledgement": (
        "The results contain modified Copernicus Climate Change Service information {year}. "
        "Neither the European Commission nor ECMWF is responsible for any use that may be made "
        "of the Copernicus information or data it contains."
    ),
}


def download(start, end, box, folder, levels=LEVELS):
    """Download what we need of CERRA from the Climate Data Store, with a file for each day.

    That can't make a selection for a box. So for each day we get about 1.3 GB, for all of Europe,
    and only keep the box. Days that are there already are skipped.

    Args:
        start, end: such as 2021-07-01 and 2021-07-15. We download whole days
        box: west, south, east and north. We keep the smallest part of the grid that has it
        folder: where to put the files
        levels: numbers of the model levels, from 1 (top) to 106 (surface)
    """
    settings = dict(locals())
    days = pd.date_range(start[:10], end[:10])
    days = [day for day in days if not Path(folder, f"{day:{FILE}}").exists()]
    if not days:
        return
    log_download(folder, "cerra.download", **settings)
    for day in days:
        parts = {name: Path(folder, f"{day:%Y-%m-%d}_{name}.grib") for name in PARTS}
        requests = make_requests(day, levels, parts)
        retrieve_from_cds({f: r for f, r in requests.items() if not f.exists()})
        profiles, pressure, rain = (open_grib(file, box) for file in parts.values())
        a, b = np.split(profiles.q.attrs["GRIB_pv"], 2)
        # The times of the forecasts are those of their start
        forecast = rain[["tp", "eva"]].rename(time="forecast")
        data = xr.merge([profiles, pressure, forecast], compat="override")
        save(data.assign(a=("edge", a), b=("edge", b)), Path(folder, f"{day:{FILE}}"))
        for file in parts.values():
            file.unlink()


def make_requests(day, levels, files):
    """Return what we want from the Climate Data Store for a day, for each of three files."""
    same = {"year": f"{day:%Y}", "month": f"{day:%m}", "day": f"{day:%d}"}
    same |= {"time": [f"{hour:02}:00" for hour in range(0, 24, 3)]}
    same |= {"data_type": "reanalysis", "data_format": "grib"}
    winds = ["u_component_of_wind", "v_component_of_wind"]
    profiles = {"variable": ["specific_humidity", *winds], "model_level": levels}
    pressure = {"variable": "surface_pressure", "product_type": "analysis"}
    rain = {"variable": ["total_precipitation", "evaporation"]}
    rain |= {"product_type": "forecast", "leadtime_hour": "3"}
    surface = {"level_type": "surface_or_atmosphere"}
    return {
        files["profiles"]: ("reanalysis-cerra-model-levels", same | profiles),
        files["pressure"]: (
            "reanalysis-cerra-single-levels",
            same | surface | pressure,
        ),
        files["rain"]: ("reanalysis-cerra-single-levels", same | surface | rain),
    }


def open_grib(file, box):
    """Return the box from a file of the Climate Data Store, with the first row in the north."""
    keys = {"indexpath": "", "read_keys": ["pv", "uvRelativeToGrid"]}
    data = xr.open_dataset(file, engine="cfgrib", backend_kwargs=keys)
    if "u" in data and data.u.attrs["GRIB_uvRelativeToGrid"] != 1:
        raise ValueError(f"The wind in {file} is not along the rows of the grid")
    if "hybrid" in data.dims:
        data = data.rename(hybrid="level")
    data = data.isel(y=slice(None, None, -1))
    longitude = (data.longitude + 180) % 360 - 180
    grid = {"latitude": data.latitude, "longitude": longitude}
    data = data.reset_coords(drop=True).assign_coords(grid)
    # Without the copy, all of Europe stays in memory: 2.6 GB for a day
    return select_domain(data, box).load().copy(deep=True)


def read(file, box=None):
    """Return a day on the original levels, and rain and evaporation apart, with our units."""
    data = select_domain(xr.open_dataset(file), box).load()
    on_levels = data[["q", "u", "v", "sp"]].drop_vars("level")
    # If we skip some levels, the edges are halfway those that we use
    a, b = data.a, data.b
    if len(data.level) < len(a) - 1:
        a, b = (skip_edges(x, data.level.values) for x in (a, b))
    edges = (a + b * data.sp).rename(edge="level")
    on_levels["top"] = edges.isel(level=slice(None, -1))
    on_levels["bottom"] = edges.isel(level=slice(1, None))

    seconds = INTERVAL.total_seconds()
    total, evaporation = data.tp / seconds, -data.eva / seconds
    # Negative evaporation is dew, which we add to the rain
    precip = total.clip(min=0) - evaporation.clip(max=0)
    surface = xr.Dataset({"precip": precip, "evap": evaporation.clip(min=0)})
    # The total is over the interval after the start of the forecast. We need the end of it
    surface = surface.rename(forecast="time")
    surface["time"] = surface.time + INTERVAL
    return on_levels, surface


def skip_edges(edges, levels):
    """Return a or b halfway the levels that we use, and at the top and the surface."""
    centre = ((edges.values[1:] + edges.values[:-1]) / 2)[levels.astype(int) - 1]
    halfway = (centre[1:] + centre[:-1]) / 2
    ends = edges.values[:1], edges.values[-1:]
    return xr.DataArray(np.concatenate([ends[0], halfway, ends[1]]), dims="edge")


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
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def preprocess(start, end, box, folder, *, boundary=BOUNDARY):
    """Return the water in two layers and everything that moves it, as input for the tracking.

    There is no liquid water and ice in it, only water vapour. The dimensions of the grid are y
    and x: see `wam2layers/utils/grid.py`.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15T06:00
        box: west, south, east and north. Or None, for everything in the files
        folder: with the files of `download`
        boundary: between the layers, as a factor of the surface pressure, plus an offset in Pa
    """
    settings = dict(locals())
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    parts, surface = [], []
    for day in pd.date_range(start.floor("D"), end):
        on_levels, rain_and_evaporation = read(Path(folder, f"{day:{FILE}}"), box)
        on_levels = on_levels.sel(time=slice(start, end))
        # One time at a time, because all at once needs over 4 GB
        for time in on_levels.time.values:
            parts.append(integrate(on_levels.sel(time=[time]), boundary))
        surface.append(rain_and_evaporation)

    layers = average_transport(xr.concat(parts, "time"))
    surface = xr.concat(surface, "time")
    surface = surface.sel(time=surface.time > start).reindex(time=layers.time)
    wam_input = wamprep.close_balance(layers.assign(surface))

    downloads = read_downloads(folder)
    wam_input = wamprep.apply_conventions(
        wam_input,
        title="CERRA data on model levels",
        credit=add_dates(CREDIT, downloads),
        history=join_history(downloads, describe_step("cerra.preprocess", **settings)),
    )
    wamprep.check_input(wam_input, box)
    return wam_input
