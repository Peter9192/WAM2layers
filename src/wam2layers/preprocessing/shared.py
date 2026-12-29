"""General preprocessing routine."""

import logging
import warnings
from itertools import product
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing import arco, cmip, era5, logger
from wam2layers.preprocessing.input_validation import validate_input
from wam2layers.preprocessing.layers import (
    convert_to_kg_water,
    correct_total_water,
    from_model_levels,
    from_pressure_levels,
    integrate,
)
from wam2layers.preprocessing.utils import add_bounds, log_once
from wam2layers.preprocessing.xarray_append import append_to_netcdf
from wam2layers.reference.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime, validate_calendar_type
from wam2layers.utils.grid import get_grid_info, in_one_piece, is_global


def get_input_dates(config: Config) -> xr.CFTimeIndex:
    """Dates for pre-processing."""
    return xr.cftime_range(
        start=config.preprocess_start_date,
        end=config.preprocess_end_date,
        freq=config.input_frequency,
        calendar=config.calendar,
    ).round("1min")  # round to whole minutes: avoids leap(micro)seconds


def get_input_data(
    datetime: CfDateTime,
    config: Config,
    data_source: Literal["ERA5", "CMIP"] = "ERA5",
) -> tuple[xr.Dataset, dict[str, str]]:
    """Retrieve input data from a specified source (e.g. ERA5, CMIP6).

    This will load the xr.Dataset required for the preprocessing routines.
        This dataset has the following coordinates: latitude, longitude, level.
            Note that for pressure level data, the level coordinates should be the air
            pressure (Pa). For model level data these are integers, counting down
            towards the surface.
            Latitude should be decreasing (from north to south), because the tracking
            uses the order of the rows and not the coordinates. In the other order,
            moisture moves south where the wind blows north.
        It has the following variables:
            q: Specific humidity at pressure levels (kg/kg)
            u: Eastward horizontal wind speed at pressure levels (m/s)
            v: Northward horizontal wind speed at pressure levels (m/s)
            ps: Air pressure at the surface (Pa)
            precip: Precipitation, including dew (kg m-2 s-1, positive)
            evap: Evaporation, without dew (kg m-2 s-1, positive)
                Both are averages over the interval that ends at this datetime.
            tcw (optional): Total column water content (kg/m2)
        If the data uses model layers, this dataset has the variable:
            dp: Pressure difference over each model layer (Pa).
        If the data uses pressure layers, the dataset will have the following additional
        variables:
            qs: Specific humidity at the surface (kg/kg)
            us: Eastward horizontal wind speed at the surface (m/s)
            vs: Northward horizontal wind speed at the surface (m/s)

    Args:
        datetime: Which day of data should be loaded
        config: WAM2layers configuration
        data_source (optional): Which source to use. Defaults to "ERA5".

    Returns:
        Prepared input data
        Attributes corresponding to the input data source
    """
    if data_source == "ERA5":
        data, input_data_attrs = era5.get_input_data(datetime, config)
    elif data_source == "CMIP":
        data = cmip.get_input_data(datetime, config)
        data.load()
        input_data_attrs = {}
    elif data_source == "ARCO":
        data, input_data_attrs = arco.get_input_data(datetime, config)
    else:
        msg = "Only the ERA5 input data loader has been implemented."
        raise NotImplementedError(msg)

    validate_input(data, config.level_type)
    return data, input_data_attrs


def prep_experiment(config_file: str | Path, data_source: Literal["ERA5", "CMIP"]):
    """Pre-process all data for a given config file.

    This function expects the following configuration settings:

    - preprocess_start_date: formatted as YYYYMMDD, e.g. '20210701'
    - preprocess_end_date: formatted as YYYYMMDD, e.g. '20210716'
    - level_type: either "pressure_levels" or "model_levels"
    - levels: "All" or a list of integers with the desired (model or pressure)
      levels.
    - input_folder: path where raw era5 input data can be found, e.g.
      /home/peter/WAM2layers/era5_2021
    - preprocessed_data_folder: path where preprocessed data should be stored.
      This directory will be created if it does not exist. E.g.
      /home/peter/WAM2layers/preprocessed_data_2021
    - filename_prefix: Fixed part of filename. This function will infer the
      variable name and add _ml for model level data. E.g. with prefix =
      "FloodCase_202107" this function will be able to find
      FloodCase_202107_ml_u.nc or FloodCase_202107_u.nc and
      FloodCase_202107_sp.nc
    """
    config = Config.from_yaml(config_file)

    if data_source == "CMIP":
        validate_calendar_type(config)

    daterange = get_input_dates(config)
    day_groups = group_timestamps_by_day(daterange)

    if config.parallel_preprocess:
        msg = (
            "Running the preprocessor in parallel is still under development.\n"
            "    Use at your own risk! If you run into issues, set \n"
            "    parallel_preprocess: false\n"
            "    in your configuration."
        )
        warnings.warn(msg)

        # We can speed up preprocessing by processing days of data in parallel:
        parallel_preprocess(day_groups, data_source, config)
    else:  # Process the data sequentially
        for datetimes in day_groups.values():
            preprocess(datetimes, data_source, config)


def get_layers(
    datetime: CfDateTime,
    data_source: Literal["ERA5", "CMIP"],
    config: Config,
    log_correction: bool = False,
) -> xr.Dataset:
    """Return the water in both layers at one time, and its transport with the wind.

    And precipitation and evaporation during the interval that ends at that time.
    """
    input_data, input_data_attrs = get_input_data(datetime, config, data_source)
    joined = in_one_piece(input_data)
    if joined is not input_data:
        log_once(
            logger,
            "The region is split in two in the input, for example at the antimeridian. "
            "Putting it in one piece to calculate the transport.",
            level=logging.WARNING,
        )
        input_data = joined
    if config.level_type == "model_levels":
        levels = from_model_levels(
            input_data[["u", "v", "q", "dp"]], config.level_layer_boundary
        )
    else:
        surface = input_data[["us", "vs", "qs", "ps"]]
        boundary = (
            config.pressure_boundary_factor * surface["ps"]
            + config.pressure_boundary_offset
        )
        levels = from_pressure_levels(input_data[["u", "v", "q"]], surface, boundary)

    water = convert_to_kg_water(levels["q"], levels["dp"])
    if "tcw" in input_data:
        water, correction = correct_total_water(water, input_data["tcw"])
        if log_correction:
            logger.info(
                "Total column water correction:\n"
                "    ratio total column water / computed integrated water vapour\n"
                f"    mean over grid for this timestep {correction.mean().item():.4f}"
            )

    ds = integrate(levels, water)
    ds["evap"], ds["precip"] = input_data["evap"], input_data["precip"]
    ds.attrs.update(input_data_attrs)
    return ds.astype("float32").load()


def preprocess(
    datetimes: xr.CFTimeIndex, data_source: Literal["ERA5", "CMIP"], config: Config
):
    """Preprocess one day of input data.

    Args:
        datetimes: Which datetimes have to be extracted.
        data_source: The name of the data source ("ERA5" or "CMIP")
        config: The WAM2layers configuration
    """
    # The transport is an average between two times, so the first time of the day also needs
    # the last one of the day before. At the very start of the data there is none. Then the
    # transport is unknown, but we still need the water at that time to start tracking
    interval = pd.Timedelta(config.input_frequency)
    previous = datetimes[0] - interval
    try:
        before = get_layers(previous, data_source, config)
    except (FileNotFoundError, KeyError):
        logger.warning(
            f"No input data at {previous}, so the transport between {previous} and "
            f"{datetimes[0]} is missing. You can track from {datetimes[0]}."
        )
        before = None

    balance = []  # averages over the domain, for each time
    for i, datetime in enumerate(datetimes):
        is_new_day = i == 0
        logger.info(datetime)

        after = get_layers(datetime, data_source, config, log_correction=is_new_day)
        if before is None:
            before = after * np.nan  # unknown, so the transport is too

        # The input has the wind at the start and end of the interval. The mean of the two
        # is an estimate of the average. Interpolating in time would give the same total
        fx = (before["fx"] + after["fx"]) / 2
        fy = (before["fy"] + after["fy"]) / 2
        area, dy, dx = get_grid_info(after)
        fz, error = calculate_fz(
            fx.values,
            fy.values,
            after["precip"].values,
            after["evap"].values,
            before["s"].values,
            after["s"].values,
            area=area[:, None],
            dy=dy,
            dx=dx,
            dt=interval.total_seconds(),
            periodic_x=is_global(after["longitude"].values),
        )
        dims = after["precip"].dims
        ds = after.assign(fx=fx, fy=fy, fz=(dims, fz), residual=(dims, error))

        known = np.isfinite(error)  # not at the edges, or at the very first time
        if known.any():
            weights = np.broadcast_to(area[:, None], error.shape)[known]
            appears, vanishes = np.maximum(error, 0), np.maximum(-error, 0)
            terms = [appears, vanishes, after["precip"].values]
            balance.append([np.average(x[known], weights=weights) for x in terms])
        before = after

        # Only now, because this splits a region across the antimeridian in two
        ds = shift_longitude(ds)
        ds = ds.expand_dims("time").astype("float32")
        add_bounds(ds)

        # Add attributes. Variables lose those of the input, because a flux is no longer the
        # wind that it was calculated from
        for var in ds.data_vars:
            ds[var].attrs.clear()
        for var in PREPROCESSED_DATA_ATTRIBUTES:
            ds[var].attrs.update(PREPROCESSED_DATA_ATTRIBUTES[var])

        # Save preprocessed data
        filename = f"{datetime.strftime('%Y-%m-%d')}_fluxes_storages.nc"
        output_path = config.preprocessed_data_folder / filename

        if is_new_day:
            comp = dict(zlib=True, complevel=8)
            encoding = {var: comp for var in ds.data_vars}
            time_encoding = {"units": "seconds since 1900-01-01"}
            encoding["time"] = time_encoding
            ds.to_netcdf(
                output_path, unlimited_dims=["time"], mode="w", encoding=encoding
            )

        else:
            append_to_netcdf(output_path, ds, expanding_dim="time")

    if balance:
        log_once(
            logger,
            "Water balance: water appears in some columns and vanishes in others, without "
            "wind, rain or evaporation in the input to explain it. This residual is "
            "divided over both layers in proportion to their water, by the vertical flux.",
        )
        appears, vanishes, rain = np.mean(balance, axis=0) * interval.total_seconds()
        logger.info(
            f"Water balance of {datetimes[0]:%Y-%m-%d}, average over the domain in mm per "
            f"{config.input_frequency}: {appears:.3g} appears, {vanishes:.3g} vanishes, "
            f"net {appears - vanishes:+.3g}. For comparison: {rain:.3g} rain"
        )


def group_timestamps_by_day(daterange: xr.CFTimeIndex) -> dict[int, xr.CFTimeIndex]:
    """Groups the date range by day, to align with the daily output files.

    Args:
        daterange: Datetimes to be preprocessed.

    Returns:
        dictionary with the days as key (formatted YYYYMMDD), and the corresponding
            datetimes as value.
    """
    return daterange.groupby(
        [date.year * 10000 + date.month * 100 + date.day for date in daterange]
    )


def parallel_preprocess(
    day_groups: dict[int, xr.CFTimeIndex], data_source: str, config: Config
):
    """Preprocess WAM2layers with parallel processes.

    The output data will be written per day, so we can split up the preprocessing
    over multiple processes where each process analyses one day of data and writes
    away the result.

    This preprocessor will be a lot more memory and CPU intensive, but will speed
    up preprocessing significantly.
    """
    pool = Pool(config.parallel_processes)
    args = product(day_groups.values(), (data_source,), (config,))
    pool.starmap(preprocess, args)


def shift_longitude(ds: xr.Dataset) -> xr.Dataset:
    """Return dataset with longitude shifted to ISO 6709 standard."""
    if (ds["longitude"].to_numpy() > 180).any() or (
        ds["longitude"].to_numpy() < 0
    ).any():
        logger.info("Shifting longitude values to a range of -180 to 180 degrees.")
        ds.coords["longitude"] = (ds.coords["longitude"] + 180) % 360 - 180
        return ds.sortby(ds.longitude)
    return ds
