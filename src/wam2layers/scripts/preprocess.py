"""Prepare data for the tracking, with the script of a dataset: `wam2layers preprocess`."""

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from wam2layers.preprocessing import run_in_parallel
from wam2layers.scripts import (
    arco_era5,
    cmip6,
    era5_model_levels,
    era5_pressure_levels,
)
from wam2layers.utils.calendar import CALENDAR_TYPES, as_cftime, validate_calendar_type

logger = logging.getLogger(__name__)


def preprocess_era5(
    *,
    filename_template: str,
    preprocessed_data_folder: Path,
    preprocess_start_date: str,
    preprocess_end_date: str,
    level_type: Literal["model_levels", "pressure_levels"],
    levels: list[int] | Literal["All"] = "All",
    level_layer_boundary: int = era5_model_levels.BOUNDARY,
    pressure_boundary_factor: float = era5_pressure_levels.BOUNDARY[0],
    pressure_boundary_offset: float = era5_pressure_levels.BOUNDARY[1],
    input_frequency: str = "1h",
    parallel_preprocess: bool = False,
    parallel_processes: int | None = None,
):
    """Prepare ERA5 data for the tracking: water and transport in two layers.

    Args:
        filename_template: Where your files are, with {year}, {month}, {day}, {levtype} and
            {variable} in it, such as era5/ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc
        preprocessed_data_folder: Folder for the results. It is created if it doesn't exist.
        preprocess_start_date: First time, such as 2021-07-01T00:00.
        preprocess_end_date: Last time, such as 2021-07-15T23:00.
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
    script, boundary = era5_model_levels, level_layer_boundary
    if level_type == "pressure_levels":
        script = era5_pressure_levels
        boundary = (pressure_boundary_factor, pressure_boundary_offset)
    run_script(
        script,
        preprocess_start_date,
        preprocess_end_date,
        input_frequency,
        processes=parallel_processes if parallel_preprocess else 1,
        files=filename_template,
        output=preprocessed_data_folder,
        levels=None if levels == "All" else levels,
        boundary=boundary,
    )


def preprocess_arco_era5(
    *,
    preprocessed_data_folder: Path,
    preprocess_start_date: str,
    preprocess_end_date: str,
    levels: list[int] | Literal["All"] = "All",
    pressure_boundary_factor: float = arco_era5.BOUNDARY[0],
    pressure_boundary_offset: float = arco_era5.BOUNDARY[1],
    input_frequency: str = "1h",
    parallel_preprocess: bool = False,
    parallel_processes: int | None = None,
):
    """Prepare ERA5 data from the cloud of Google, for the whole globe. No need to download.

    Args:
        preprocessed_data_folder: Folder for the results. It is created if it doesn't exist.
        preprocess_start_date: First time, such as 2021-07-01T00:00.
        preprocess_end_date: Last time, such as 2021-07-15T23:00.
        levels: Pressures in hPa. All uses every level.
        pressure_boundary_factor: The boundary between the layers is at this factor times the
            surface pressure, plus the offset.
        pressure_boundary_offset: See the factor, in Pa.
        input_frequency: This data is hourly.
        parallel_preprocess: Prepare several days at once.
        parallel_processes: How many days at once. By default, the number of processors.
    """
    run_script(
        arco_era5,
        preprocess_start_date,
        preprocess_end_date,
        input_frequency,
        processes=parallel_processes if parallel_preprocess else 1,
        output=preprocessed_data_folder,
        levels=None if levels == "All" else levels,
        boundary=(pressure_boundary_factor, pressure_boundary_offset),
    )


def preprocess_cmip(
    *,
    filename_template: str,
    preprocessed_data_folder: Path,
    preprocess_start_date: str,
    preprocess_end_date: str,
    levels: list[int] | Literal["All"] = "All",
    pressure_boundary_factor: float = cmip6.BOUNDARY[0],
    pressure_boundary_offset: float = cmip6.BOUNDARY[1],
    calendar: CALENDAR_TYPES = "standard",
    input_frequency: str = "6h",
    parallel_preprocess: bool = False,
    parallel_processes: int | None = None,
):
    """Prepare data of a CMIP6 climate model for the tracking.

    It needs these variables, for one model, experiment and member: hus, huss, ua, uas, va and vas
    from the table 6hrPlevPt, ps from 6hrLev, and pr and hfls from 3hr.

    Args:
        filename_template: Where your files are, with {variable} in it, such as
            cmip6/{variable}_*.nc
        preprocessed_data_folder: Folder for the results. It is created if it doesn't exist.
        preprocess_start_date: First time, such as 2010-01-01T00:00.
        preprocess_end_date: Last time, such as 2010-01-31T18:00.
        levels: Pressures in Pa. All uses every level that humidity and wind share.
        pressure_boundary_factor: The boundary between the layers is at this factor times the
            surface pressure, plus the offset.
        pressure_boundary_offset: See the factor, in Pa.
        calendar: Calendar of the data.
        input_frequency: Interval of your files. We only support 6-hourly data.
        parallel_preprocess: Prepare several days at once. Each needs memory for a day of data.
        parallel_processes: How many days at once. By default, the number of processors.
    """
    validate_calendar_type(filename_template.format(variable="ua"), calendar)
    run_script(
        cmip6,
        preprocess_start_date,
        preprocess_end_date,
        input_frequency,
        calendar,
        processes=parallel_processes if parallel_preprocess else 1,
        files=filename_template,
        output=preprocessed_data_folder,
        levels=None if levels == "All" else levels,
        boundary=(pressure_boundary_factor, pressure_boundary_offset),
    )


def run_script(
    script, start, end, frequency, calendar="standard", *, processes, **settings
):
    """Run a script that prepares data, for several days at once if there are more processes."""
    if pd.Timedelta(frequency) != script.INTERVAL:
        logger.warning(
            f"This data has an interval of {script.INTERVAL}, but input_frequency is "
            f"{frequency}. Update it before you start tracking"
        )
    start, end = as_cftime(start, calendar), as_cftime(end, calendar)
    if start > end:
        raise ValueError(f"The end ({end}) should be later than the start ({start})")

    period = start.isoformat(), end.isoformat()
    if processes == 1:
        script.main(*period, **settings)
    else:
        run_in_parallel(
            script.main, *period, processes=processes, calendar=calendar, **settings
        )
