# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../../..", editable = true }
# ///
"""Prepare ERA5 data for WAM2layers, on model levels or pressure levels.

uv run src/wam2layers/scripts/preprocess/era5.py 2021-07-01 2021-07-14 \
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
from wam2layers.provenance import add_dates, describe_step

logger = logging.getLogger(__name__)

FILES = "era5/ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
MODEL_LEVELS = list(range(1, 138))  # all, from the top of the atmosphere to the surface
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


def read(files, day, level_type, levels):
    """Return a day and the hour before on the original levels, with our units."""
    levtype = {"model_levels": "_ml", "pressure_levels": "_pl"}[level_type]
    names = ["sp", "tp", "e"]
    if level_type == "pressure_levels":  # they can end far above the surface
        names += ["d2m", "u10", "v10"]
    profiles = [open_variable(files, day, name, levtype) for name in ["q", "u", "v"]]
    surface = [open_variable(files, day, name) for name in names]
    on_levels = xr.merge(profiles + surface, join="exact")
    if levels:
        on_levels = on_levels.sel(level=levels)
    try:
        on_levels["tcw"] = open_variable(files, day, "tcw")
    except FileNotFoundError:
        logger.warning("No total column water, so we only use the water vapour")

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    seconds = INTERVAL.total_seconds()
    on_levels["precip"] = (
        1000 * (on_levels.tp.clip(min=0) + on_levels.e.clip(min=0)) / seconds
    )
    on_levels["evap"] = 1000 * -on_levels.e.clip(max=0) / seconds
    return on_levels


def open_variable(files, day, name, levtype=""):
    """Return one variable, for a day and the hour before."""
    paths = [
        files.format(
            year=t.year, month=t.month, day=t.day, levtype=levtype, variable=name
        )
        for t in [day - INTERVAL, day]
    ]
    if not Path(paths[0]).exists():  # the very start of the data
        paths = paths[1:]

    parts = []
    for path in dict.fromkeys(paths):  # files can also have more than a day
        data = xr.open_dataarray(path)
        # Files of the new Climate Data Store have extra coordinates, and other names
        data = data.drop_vars(["number", "expver"], errors="ignore")
        names = {
            "valid_time": "time",
            "model_level": "level",
            "pressure_level": "level",
        }
        data = data.rename({old: new for old, new in names.items() if old in data.dims})
        data = data.sel(time=slice(day - INTERVAL, day + pd.Timedelta("23h")))
        parts.append(data.astype("float32").load())  # half the memory of float64
    return xr.concat(parts, "time").rename(name)


def level_thickness(surface_pressure, levels):
    """Return the difference in pressure between the edges of each level [Pa].

    The pressure at the edges is a + b * surface pressure. The table has a and b for all 137
    on_levels. If we skip some levels, the edges are halfway those that we use.
    """
    ab = pd.read_csv(TABLE)[["a [Pa]", "b"]].values
    if len(levels) < 137:
        centre = ((ab[1:] + ab[:-1]) / 2)[np.array(levels, dtype=int) - 1]
        ab = np.concatenate([ab[:1], (centre[1:] + centre[:-1]) / 2, ab[-1:]])
    da, db = (xr.DataArray(x, {"level": levels}) for x in np.diff(ab, axis=0).T)
    return da + db * surface_pressure


def integrate_model_levels(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    thickness = level_thickness(on_levels.sp, on_levels.level.values)
    water = on_levels.q * thickness / 9.80665  # kg m-2
    moving = xr.Dataset(
        {"s": water, "fx": water * on_levels.u, "fy": water * on_levels.v}
    )
    lower = moving.sel(level=moving.level > boundary).sum("level", skipna=False)
    upper = moving.sel(level=moving.level <= boundary).sum("level", skipna=False)
    return xr.concat([lower, upper], pd.Index(["lower", "upper"], name="layer"))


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


def preprocess_era5(
    preprocess_start_date: str,
    preprocess_end_date: str,
    *,
    filename_template: str = FILES,
    preprocessed_data_folder: Path,
    level_type: Literal["model_levels", "pressure_levels"],
    levels: list[int] | Literal["All"] = "All",
    level_layer_boundary: int = 111,
    pressure_boundary_factor: float = 0.72878581,
    pressure_boundary_offset: float = 7438.803223,
    input_frequency: str = "1h",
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
        input_frequency: Interval of your files. We only support hourly data.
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

    for day in pd.date_range(start[:10], end[:10]):
        on_levels = read(filename_template, day, level_type, levels)
        if level_type == "model_levels":
            layers = integrate_model_levels(on_levels, level_layer_boundary)
        else:
            boundary = pressure_boundary_factor, pressure_boundary_offset
            layers = integrate_pressure_levels(on_levels, boundary)
        if "tcw" in on_levels:
            layers = add_clouds(layers, on_levels.tcw)

        layers = average_transport(layers)
        layers = layers.assign(precip=on_levels.precip, evap=on_levels.evap)
        wam_input = wamprep.close_balance(layers)

        wam_input = wam_input.sel(time=f"{day:%Y-%m-%d}").sel(time=slice(start, end))
        wam_input = wamprep.apply_conventions(
            wam_input,
            title=f"ERA5 data on {level_type.replace('_', ' ')}",
            credit=add_dates(CREDIT, downloads=""),
            history=describe_step("preprocess_era5", **settings),
        )
        wamprep.check_input(wam_input)
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, preprocessed_data_folder, calendar="standard")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(preprocess_era5)
