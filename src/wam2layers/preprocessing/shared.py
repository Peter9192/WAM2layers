"""Preprocessing with a config file: this calls one of the scripts with those settings."""

import warnings
from functools import partial
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Literal

from wam2layers.config import Config
from wam2layers.preprocessing.tools import times_by_day
from wam2layers.scripts import (
    arco_era5,
    cmip6,
    era5_model_levels,
    era5_pressure_levels,
)
from wam2layers.utils.calendar import validate_calendar_type


def prep_experiment(
    config_file: str | Path, data_source: Literal["ERA5", "CMIP", "ARCO"]
):
    """Preprocess all data for a given config file."""
    config = Config.from_yaml(config_file)
    levels = None if config.levels == "All" else tuple(config.levels)
    boundary = (config.pressure_boundary_factor, config.pressure_boundary_offset)
    settings = {
        "output": config.preprocessed_data_folder,
        "frequency": config.input_frequency,
        "calendar": config.calendar,
    }

    if data_source == "ERA5" and config.level_type == "model_levels":
        script = era5_model_levels
        levels = levels or era5_model_levels.ALL_LEVELS
        boundary = config.level_layer_boundary
    elif config.level_type != "pressure_levels":
        raise ValueError(f"For {data_source} data, only pressure levels are supported.")
    elif data_source == "ERA5":
        script = era5_pressure_levels
    elif data_source == "CMIP":
        script = cmip6
        validate_calendar_type(config)
    else:
        script = arco_era5
        if config.calendar != "proleptic_gregorian":
            raise ValueError(
                "ARCO-ERA5 data is on a 'proleptic_gregorian' calendar.\n"
                "Please set this calendar in your configuration file."
            )

    if script is not arco_era5:  # that comes from the cloud
        settings["files"] = config.filename_template
    run = partial(script.main, levels=levels, boundary=boundary, **settings)

    start, end = config.preprocess_start_date, config.preprocess_end_date
    if not config.parallel_preprocess:
        run(start, end)
        return

    warnings.warn(
        "Running the preprocessor in parallel is still under development.\n"
        "    Use at your own risk! If you run into issues, set \n"
        "    parallel_preprocess: false\n"
        "    in your configuration."
    )
    days = times_by_day(start, end, config.input_frequency, config.calendar)
    with Pool(config.parallel_processes) as pool:
        pool.starmap(run, [(times[0], times[-1]) for times in days])
