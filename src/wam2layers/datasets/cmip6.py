# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare data of a CMIP6 climate model for WAM2layers.

uv run src/wam2layers/datasets/cmip6.py 2010-01-01 2010-01-31 \
    --preprocessed-data-folder wam_input

It needs these variables, for one model, experiment and member:

- 6hrPlevPt: hus, ua and va on pressure levels, and huss, uas and vas near the surface
- 6hrLev: ps
- 3hr: pr and hfls

Tested with MPI-ESM1-2-LR, historical, r1i1p1f1, on its own grid (gn), for 1 to 5 January 2010.
That is a Gaussian grid: the steps in latitude differ by less than 1%, so we don't regrid.
This model has humidity on 28 levels and wind on 7, so we use those 7. Other models should
work if they have the same variables on a regular grid, but we didn't try any.
"""

import logging
from glob import glob
from pathlib import Path
from typing import Literal

import cyclopts
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.provenance import describe_step
from wam2layers.utils.calendar import CALENDAR_TYPES, as_cftime

logger = logging.getLogger(__name__)

FILES = "cmip/{variable}_*.nc"
INTERVAL = pd.Timedelta("6h")  # between two times in the data
LATENT_HEAT = 2.45e6  # J kg-1
CALENDAR = xr.coders.CFDatetimeCoder(use_cftime=True)  # models can have their own
SOURCE = "CMIP6, {institution_id} {source_id}, {experiment_id}, {variant_label}"


def open_variable(name, files, times):
    """Return a variable at some times, that can be in more files with a period each."""
    parts = []
    for path in sorted(glob(files.format(variable=name))):
        part = xr.open_dataset(path, decode_times=CALENDAR)[name].sel(time=times)
        if part.time.size > 0:
            parts.append(part)
    return xr.concat(parts, "time").drop_vars("height", errors="ignore").load()


def read(files, day, levels):
    """Return a day and the 6 hours before, on the original levels, with our units."""
    # Values at one time, from the tables 6hrPlevPt and 6hrLev
    times = slice(day - INTERVAL, day + 3 * INTERVAL)
    names = ["ua", "va", "hus", "uas", "vas", "huss", "ps"]
    variables = [open_variable(name, files, times) for name in names]
    # Humidity can have more levels than wind: "inner" keeps those that they have in common
    on_levels = xr.merge(variables, join="inner", combine_attrs="drop")
    if levels:
        on_levels = on_levels.sel(plev=levels)

    # Averages over 3 hours from the table 3hr, with the time in the middle. Combine two of
    # them, with the time at the end
    times = slice(day - 2 * INTERVAL, day + 3 * INTERVAL)
    variables = [open_variable(name, files, times) for name in ["pr", "hfls"]]
    surface = xr.merge(variables, join="exact", combine_attrs="drop")
    surface = surface.coarsen(time=2).mean()
    surface["time"] = surface.indexes["time"] + pd.Timedelta("3h")

    # Negative evaporation is dew: add it to the rain
    evaporation = surface.hfls / LATENT_HEAT  # W m-2 to kg m-2 s-1
    on_levels["precip"] = surface.pr.clip(min=0) - evaporation.clip(max=0)
    on_levels["evap"] = evaporation.clip(min=0)

    names = {"lat": "latitude", "lon": "longitude", "plev": "level"}
    on_levels = on_levels.rename(names | {"ua": "u", "va": "v", "hus": "q"})
    return on_levels.sortby("latitude", ascending=False)  # many are south to north


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    factor, offset = boundary
    surface = {
        "u": on_levels.uas,
        "v": on_levels.vas,
        "q": on_levels.huss,
        "p": on_levels.ps,
    }
    layers = wamprep.points_to_layers(
        on_levels[["u", "v", "q"]], xr.Dataset(surface), factor * on_levels.ps + offset
    )

    return layers.assign(precip=on_levels.precip, evap=on_levels.evap)


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def preprocess_cmip(
    preprocess_start_date: str,
    preprocess_end_date: str,
    *,
    filename_template: str = FILES,
    preprocessed_data_folder: Path,
    levels: list[int] | Literal["All"] = "All",
    pressure_boundary_factor: float = 0.72878581,
    pressure_boundary_offset: float = 7438.803223,
    calendar: CALENDAR_TYPES | None = None,
    input_frequency: str | None = None,
    parallel_preprocess: bool = False,
    parallel_processes: int | None = None,
):
    """Prepare data of a CMIP6 climate model for the tracking.

    It needs these variables, for one model, experiment and member: hus, huss, ua, uas, va and vas
    from the table 6hrPlevPt, ps from 6hrLev, and pr and hfls from 3hr.

    Args:
        preprocess_start_date: First time, such as 2010-01-01.
        preprocess_end_date: Last time, such as 2010-01-14 or 2010-01-14T06:00.
        filename_template: Where your files are, with {variable} in it.
        preprocessed_data_folder: Folder for the results. It is created if it doesn't exist.
        levels: Pressures in Pa. All uses every level that humidity and wind share.
        pressure_boundary_factor: The boundary between the layers is at this factor times the
            surface pressure, plus the offset.
        pressure_boundary_offset: See the factor, in Pa.
        calendar: You don't need this any more: we use that of the data.
        input_frequency: You don't need this any more: it is always 6 hours.
        parallel_preprocess: Prepare several days at once. Each needs memory for a day of data.
        parallel_processes: How many days at once. By default, the number of processors.
    """
    settings = dict(locals())
    file = glob(filename_template.format(variable="ua"))[0]
    example = xr.open_dataset(file, decode_times=CALENDAR)
    times = example.indexes["time"]
    from_data = times[0].calendar
    if calendar:  # the same can have two names, such as noleap and 365_day
        calendar = as_cftime("2000-01-01", calendar).calendar
        both = {calendar, from_data}
        if len(both) > 1 and both != {"standard", "proleptic_gregorian"}:
            logger.warning(
                f"calendar is {calendar}, but that of the data is {from_data}. We use that of the "
                "data. You can remove the setting"
            )
    calendar = settings["calendar"] = from_data
    if times[1] - times[0] != INTERVAL:
        raise ValueError(f"We need data every 6 hours. {file} has {times[:2]}")
    wamprep.check_period(
        preprocess_start_date, preprocess_end_date, input_frequency, INTERVAL, calendar
    )
    if parallel_preprocess:  # call this function for each day, several at once
        return wamprep.run_in_parallel(preprocess_cmip, **settings)

    start, end = preprocess_start_date, preprocess_end_date
    levels = None if levels == "All" else levels
    boundary = pressure_boundary_factor, pressure_boundary_offset

    # All CMIP6 files say where they come from, but the references depend on the model
    credit = {"source": SOURCE.format(**example.attrs)}
    credit["license"] = example.attrs.get("license", "")
    credit["references"] = example.attrs.get("references") or credit["source"]
    history = describe_step("preprocess_cmip", **settings)
    for day in xr.date_range(start[:10], end[:10], calendar=calendar, use_cftime=True):
        on_levels = read(filename_template, day, levels)
        layers = integrate(on_levels, boundary)
        layers = average_transport(layers)
        wam_input = wamprep.close_balance(layers)

        wam_input = wam_input.sel(time=f"{day:%Y-%m-%d}").sel(time=slice(start, end))
        wam_input = wamprep.apply_conventions(
            wam_input, title="CMIP6 data", credit=credit, history=history
        )
        wamprep.check_input(wam_input)
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, preprocessed_data_folder)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(preprocess_cmip)
