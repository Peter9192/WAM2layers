# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[cds]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Download ERA5 data, and prepare it for WAM2layers. On model levels or pressure levels.

In Python: `download` and `preprocess`. Or for files that you have, a command for each day:

uv run src/wam2layers/datasets/era5.py 2021-07-01 2021-07-14 \
    --level-type model_levels --preprocessed-data-folder wam_input
"""

import logging
from pathlib import Path
from typing import Literal

import cyclopts
import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.downloading import (
    cds_area,
    has_times,
    log_download,
    read_downloads,
    retrieve_from_cds,
)
from wam2layers.provenance import add_dates, describe_step, join_history
from wam2layers.utils.grid import select_domain

logger = logging.getLogger(__name__)

FILES = "ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
MODEL_LEVELS = list(range(1, 138))  # all, from the top of the atmosphere to the surface
# In our files, and in the Climate Data Store
SURFACE = {
    "sp": "surface_pressure",
    "tp": "total_precipitation",
    "e": "total_evaporation",
    "tcw": "total_column_water",
}
PROFILES = {"u": "131", "v": "132", "q": "133"}
# A selection of the model levels that saves space, with most of them near the surface
LEVELS = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120, 123, 125, 128]
LEVELS += [130, 131, 132, 133, 134, 135, 136, 137]
# Between the layers: lowest level of the upper layer, or factor of surface pressure and Pa
BOUNDARY = {"model_levels": 111, "pressure_levels": (0.72878581, 7438.803223)}
INTERVAL = pd.Timedelta("1h")  # between two times in the data
TABLE = Path(__file__).parent / "tableERA5model_to_pressure.csv"
CREDIT = {
    "source": "ERA5, https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5",
    "references": (
        "ERA5: https://doi.org/10.1002/qj.3803 (paper), https://doi.org/10.24381/cds.adbb2d47 "
        "(single levels), https://doi.org/10.24381/cds.143582cf (model levels) or "
        "https://doi.org/10.24381/cds.bd0915c6 (pressure levels), {accessed}"
    ),
    "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
    "acknowledgement": (
        "The results contain modified Copernicus Climate Change Service information {year}. "
        "Neither the European Commission nor ECMWF is responsible for any use that may be made "
        "of the Copernicus information or data it contains."
    ),
}


def download(start, end, box, folder, levels=LEVELS):
    """Download ERA5 on model levels from the Climate Data Store, with a file per day and variable.

    You need an account and a key: https://cds.climate.copernicus.eu/how-to-api. Data on model
    levels comes from tape, so it can take hours. Files that are there already are skipped.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15T06:00
        box: west, south, east and north
        folder: where to put the files
        levels: numbers of the model levels, from 1 (top) to 137 (surface)
    """
    settings = dict(locals())
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    same = {"grid": [0.25, 0.25], "area": cds_area(box), "data_format": "netcdf"}
    same |= {"download_format": "unarchived"}
    same_ml = {"class": "ea", "expver": "1", "stream": "oper", "type": "an"}
    same_ml |= {"levtype": "ml", "levelist": levels}
    requests = {}
    for day in pd.date_range(start.floor("D"), end):
        hours = pd.date_range(day, periods=24, freq=INTERVAL)
        hours = hours[(hours >= start) & (hours <= end)]
        when = {"date": f"{day:%Y-%m-%d}", "time": list(hours.strftime("%H:%M"))}
        for name, variable in SURFACE.items():
            request = same | when | {"product_type": "reanalysis", "variable": variable}
            file = Path(file_name(f"{folder}/{FILES}", day, name))
            if not has_times(file, hours):
                requests[file] = "reanalysis-era5-single-levels", request
        for name, number in PROFILES.items():
            request = same | same_ml | when | {"param": number}
            file = Path(file_name(f"{folder}/{FILES}", day, name, "_ml"))
            if not has_times(file, hours):
                requests[file] = "reanalysis-era5-complete", request
    if requests:
        log_download(folder, "era5.download", **settings)
        retrieve_from_cds(requests)


def file_name(files, day, name, levtype=""):
    """Return the name of the file with one variable for one day."""
    date = {"year": day.year, "month": day.month, "day": day.day}
    return files.format(**date, levtype=levtype, variable=name)


def read(files, times, level_type, levels, clouds=True, box=None):
    """Return some hours of one day on the original levels, with our units."""
    levtype = {"model_levels": "_ml", "pressure_levels": "_pl"}[level_type]
    names = ["sp", "tp", "e"]
    if level_type == "pressure_levels":  # they can end far above the surface
        names += ["d2m", "u10", "v10"]
    if clouds:
        names += ["tcw"]
    data = [open_variable(files, times, name, levtype, box) for name in ["q", "u", "v"]]
    data += [open_variable(files, times, name, box=box) for name in names]
    on_levels = xr.merge(data, join="exact")
    if levels:
        on_levels = on_levels.sel(level=levels)

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    seconds = INTERVAL.total_seconds()
    on_levels["precip"] = (
        1000 * (on_levels.tp.clip(min=0) + on_levels.e.clip(min=0)) / seconds
    )
    on_levels["evap"] = 1000 * -on_levels.e.clip(max=0) / seconds
    return on_levels


def open_variable(files, times, name, levtype="", box=None):
    """Return one variable, for some hours of one day."""
    data = xr.open_dataarray(file_name(files, times[0], name, levtype))
    # Files of the new Climate Data Store have extra coordinates, and other names
    data = data.drop_vars(["number", "expver"], errors="ignore")
    names = {"valid_time": "time", "model_level": "level", "pressure_level": "level"}
    data = data.rename({old: new for old, new in names.items() if old in data.dims})
    missing = pd.DatetimeIndex(times).difference(data.indexes["time"])
    if len(missing):
        file = file_name(files, times[0], name, levtype)
        raise ValueError(f"{file} doesn't have {missing[0]}. We need every hour")
    data = data.sel(time=times)
    # Half the memory of float64
    return select_domain(data, box).astype("float32").load().rename(name)


def level_edges(surface_pressure, levels):
    """Return the pressure at the top and at the bottom of each level [Pa].

    The pressure at the edges is a + b * surface pressure. The table has a and b for all 137
    levels. If we skip some levels, the edges are halfway those that we use.
    """
    ab = pd.read_csv(TABLE)[["a [Pa]", "b"]].values
    if len(levels) < 137:
        centre = ((ab[1:] + ab[:-1]) / 2)[np.array(levels, dtype=int) - 1]
        ab = np.concatenate([ab[:1], (centre[1:] + centre[:-1]) / 2, ab[-1:]])
    a, b = (xr.DataArray(x, dims="level") for x in ab.T)
    edges = a + b * surface_pressure
    top, bottom = edges.isel(level=slice(None, -1)), edges.isel(level=slice(1, None))
    return top.assign_coords(level=levels), bottom.assign_coords(level=levels)


def integrate_model_levels(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    top, bottom = level_edges(on_levels.sp, on_levels.level.values)
    if isinstance(boundary, int):  # number of the lowest level in the upper layer
        pressure = bottom.sel(level=bottom.level <= boundary).isel(level=-1, drop=True)
    else:
        factor, offset = boundary
        pressure = factor * on_levels.sp + offset
    return wamprep.levels_to_layers(on_levels, top, bottom, pressure)


def integrate_pressure_levels(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    factor, offset = boundary

    # The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
    celsius = on_levels.d2m - 273.15
    vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    q_surface = ratio * vapour / (on_levels.sp - (1 - ratio) * vapour)  # kg kg-1

    surface = xr.Dataset(
        {
            "u": on_levels.u10,
            "v": on_levels.v10,
            "q": q_surface,
            "p": on_levels.sp,
        }
    )
    profiles = on_levels[["u", "v", "q"]]
    profiles["level"] = profiles.level.astype("float32") * 100  # hPa to Pa
    return wamprep.points_to_layers(profiles, surface, factor * on_levels.sp + offset)


def add_clouds(layers, total_column_water):
    """Add liquid water and ice, that are not in the humidity, in proportion to the vapour."""
    return layers * (total_column_water / layers.s.sum("layer"))


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def preprocess(
    start,
    end,
    box,
    folder,
    *,
    level_type="model_levels",
    levels=None,
    clouds=True,
    boundary=None,
    files=FILES,
    hours_at_once=24,
):
    """Return the water in two layers and everything that moves it, as input for the tracking.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15T06:00. Only a date
            is the start of that day
        box: west, south, east and north. Or None, for everything in the files
        folder: with the files
        level_type: model_levels or pressure_levels
        levels: numbers of the model levels, or pressures in hPa. By default, all in the files
        clouds: also count liquid water and ice. This needs the total column water (tcw)
        boundary: between the layers, as a factor of the surface pressure and an offset in Pa.
            Or the number of the lowest model level in the upper layer. See BOUNDARY
        files: names of the files, with {year}, {month}, {day}, {levtype} and {variable} in it
        hours_at_once: how much to read at a time. With 1, a day of the whole globe fits in 5 GB
            of memory. But files of the Climate Data Store can have a whole day in one block, and
            then it takes up to 24 times as long
    """
    boundary = boundary or BOUNDARY[level_type]
    settings = dict(locals())
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    times = pd.date_range(start, end, freq=INTERVAL)
    parts = [  # of a day, because each day has its own files
        day[i : i + hours_at_once]
        for day in times.groupby(times.date).values()
        for i in range(0, len(day), hours_at_once)
    ]
    results = []
    for hours in parts:
        on_levels = read(f"{folder}/{files}", hours, level_type, levels, clouds, box)
        if level_type == "model_levels":
            layers = integrate_model_levels(on_levels, boundary)
        else:
            layers = integrate_pressure_levels(on_levels, boundary)
        if clouds:
            layers = add_clouds(layers, on_levels.tcw)
        results.append(layers.assign(precip=on_levels.precip, evap=on_levels.evap))

    layers = xr.concat(results, "time")
    del results  # over 1 GB for a day of the whole globe, and the same for the layers
    layers = average_transport(layers)
    wam_input = wamprep.close_balance(layers)
    del layers
    downloads = read_downloads(folder)
    with xr.open_dataset(file_name(f"{folder}/{files}", start, "sp")) as file:
        # ERA5 from elsewhere has its credit in the files: `arco_era5.download_model_levels`
        credit = CREDIT | {k: v for k, v in file.attrs.items() if k in CREDIT}
    wam_input = wamprep.apply_conventions(
        wam_input,
        title=f"ERA5 data on {level_type.replace('_', ' ')}",
        credit=add_dates(credit, downloads),
        history=join_history(downloads, describe_step("era5.preprocess", **settings)),
    )
    wamprep.check_input(wam_input, box)
    return wam_input


def preprocess_era5(
    preprocess_start_date: str,
    preprocess_end_date: str,
    *,
    filename_template: str = f"era5/{FILES}",
    preprocessed_data_folder: Path,
    level_type: Literal["model_levels", "pressure_levels"],
    levels: list[int] | Literal["All"] = "All",
    level_layer_boundary: int = 111,
    pressure_boundary_factor: float = 0.72878581,
    pressure_boundary_offset: float = 7438.803223,
    clouds: bool = True,
    input_frequency: str | None = None,
    parallel_preprocess: bool = False,
    parallel_processes: int | None = None,
):
    """Prepare ERA5 data for the tracking: water and transport in two layers, a file for each day.

    Args:
        preprocess_start_date: First time, such as 2021-07-01.
        preprocess_end_date: Last time, such as 2021-07-14 or 2021-07-14T06:00.
        filename_template: Where your files are, with {year}, {month}, {day}, {levtype} and
            {variable} in it.
        preprocessed_data_folder: Folder for the results. It is created if it doesn't exist.
        level_type: Which levels your files have.
        levels: Numbers of the model levels, or pressures in hPa. All uses those in the files.
        level_layer_boundary: Model levels with a higher number are in the lower layer.
        pressure_boundary_factor: On pressure levels, the boundary between the layers is at this
            factor times the surface pressure, plus the offset.
        pressure_boundary_offset: See the factor, in Pa.
        clouds: Also count liquid water and ice, if you have files with the total column water.
        input_frequency: You don't need this any more: it is always an hour.
        parallel_preprocess: Prepare several days at once. Each needs memory for a day of data.
        parallel_processes: How many days at once. By default, the number of processors.
    """
    settings = dict(locals())
    wamprep.check_period(
        preprocess_start_date, preprocess_end_date, input_frequency, INTERVAL
    )
    if parallel_preprocess:  # call this function for each day, several at once
        return wamprep.run_in_parallel(preprocess_era5, **settings)

    start, end = preprocess_start_date, preprocess_end_date
    if levels == "All":
        levels = MODEL_LEVELS if level_type == "model_levels" else None
    boundary = pressure_boundary_factor, pressure_boundary_offset
    if level_type == "model_levels":
        boundary = level_layer_boundary

    for day in pd.date_range(start[:10], end[:10]):
        # The file of the last day can end at the last time. A date means the whole day
        last = min(day + pd.Timedelta("23h"), pd.Period(end).end_time.floor("h"))
        first = day - INTERVAL  # the transport is an average, so it needs this hour too
        if not Path(file_name(filename_template, first, "sp")).exists():
            first = day  # the very start of the data
        files = [Path(file_name(filename_template, x, "tcw")) for x in [first, day]]
        has_clouds = clouds and all(file.exists() for file in files)
        if clouds and not has_clouds:
            logger.warning("No total column water, so we only use the water vapour")
        wam_input = preprocess(
            first,
            last,
            box=None,
            folder=Path(filename_template).parent,
            level_type=level_type,
            levels=levels,
            clouds=has_clouds,
            boundary=boundary,
            files=Path(filename_template).name,
        )
        wam_input = wam_input.sel(time=f"{day:%Y-%m-%d}").sel(time=slice(start, end))
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, preprocessed_data_folder, calendar="standard")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(preprocess_era5)
