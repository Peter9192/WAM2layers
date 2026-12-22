"""General preprocessing routine."""

import warnings
from itertools import product
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Literal, Union

import growcdf
import lonbox
import numpy as np
import xarray as xr
from partialcolumn import Layers, Points

from wam2layers.config import Config
from wam2layers.preprocessing import arco, cmip, era5, logger
from wam2layers.preprocessing.input_validation import validate_input
from wam2layers.preprocessing.utils import add_bounds
from wam2layers.reference.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, validate_calendar_type


VARIABLES = "fx_upper fy_upper fx_lower fy_lower s_upper s_lower evap precip".split()
ENCODING = {name: {"zlib": True, "complevel": 8} for name in VARIABLES}
ENCODING["time"] = {"units": "seconds since 1900-01-01"}


def get_input_dates(config: Config) -> xr.CFTimeIndex:
    """Dates for pre-processing."""
    return xr.date_range(
        start=config.preprocess_start_date,
        end=config.preprocess_end_date,
        freq=config.input_frequency,
        calendar=config.calendar,
        use_cftime=True,
    ).round(
        "1min"
    )  # round to whole minutes: avoids leap(micro)seconds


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
        It has the following variables:
            q: Specific humidity at pressure levels (kg/kg)
            u: Eastward horizontal wind speed at pressure levels (m/s)
            v: Northward horizontal wind speed at pressure levels (m/s)
            ps: Air pressure at the surface (Pa)
            twc (optional): Total column water content (kg/m2)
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

    validate_input(data, config)
    return data, input_data_attrs


def prep_experiment(
    config_file: Union[str, Path], data_source: Literal["ERA5", "CMIP"]
):
    """Pre-process all data for a given config file.

    This function expects the following configuration settings:

    - preprocess_start_date: formatted as YYYYMMDD, e.g. '20210701'
    - preprocess_end_date: formatted as YYYYMMDD, e.g. '20210716'
    - level_type: either "pressure_levels" or "model_levels"
    - levels: "all" or a list of integers with the desired (model or pressure)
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
        for _, datetimes in day_groups.items():
            preprocess(datetimes, data_source, config)


def preprocess(
    datetimes: xr.CFTimeIndex, data_source: Literal["ERA5", "CMIP"], config: Config
):
    """Preprocess one day of input data.

    Args:
        datetimes: Which datetimes have to be extracted.
        data_source: The name of the data source ("ERA5" or "CMIP")
        config: The WAM2layers configuration
    """
    filename = f"{datetimes[0].strftime('%Y-%m-%d')}_fluxes_storages.nc"
    output_path = config.preprocessed_data_folder / filename
    output_path.unlink(missing_ok=True)

    with growcdf.Writer(output_path, encoding=ENCODING) as output:
        for datetime in datetimes:
            logger.info(datetime)
            input_data, input_data_attrs = get_input_data(datetime, config, data_source)

            ds, correction = integrate_two_layers(input_data, config)
            if correction is not None and datetime == datetimes[0]:
                logger.info(
                    "Total column water correction:\n"
                    "    ratio total column water / computed integrated water vapour\n"
                    f"    mean over grid for this timestep {correction.mean():.4f}"
                )

            ds = ds.expand_dims("time").astype("float32")
            ds = lonbox.start_at(ds, -180)
            add_bounds(ds)
            for var in PREPROCESSED_DATA_ATTRIBUTES:
                ds[var].attrs.update(PREPROCESSED_DATA_ATTRIBUTES[var])
            ds.attrs.update(input_data_attrs)
            output.append(ds)


def integrate_two_layers(
    data: xr.Dataset, config: Config
) -> tuple[xr.Dataset, np.ndarray | None]:
    """Calculate storage and fluxes in the upper and lower layer.

    Args:
        data: input data for one moment, as described in `get_input_data`.
        config: the settings `level_type`, `level_layer_boundary`, `pressure_boundary_factor`
            and `pressure_boundary_offset` tell where the boundary between the layers is.

    Returns:
        Dataset with the preprocessed variables
        Factor with which these were multiplied to match the total column water, if available
    """
    data = data.transpose("level", "latitude", "longitude")
    values = {name: data[name].values for name in data.data_vars}
    ps = values["ps"]

    if config.level_type == "model_levels":
        # The values are averages over layers, and the boundary is an edge between two of them
        edges = np.concatenate([np.zeros((1, *ps.shape)), np.cumsum(values["dp"], axis=0)])
        boundary = edges[np.sum(data["level"].values <= config.level_layer_boundary)]
        columns, surface = Layers(edges), edges[-1]
        ends = {"q": {}, "u": {}, "v": {}}
    else:
        # The values are at points. Add the surface, and the top of the atmosphere: no moisture,
        # and the same wind as at the highest level.
        boundary = config.pressure_boundary_factor * ps + config.pressure_boundary_offset
        columns, surface = Points(data["level"].values, start=0.0, end=ps), ps
        ends = {
            "q": {"start": 0.0, "end": values["qs"]},
            "u": {"end": values["us"]},
            "v": {"end": values["vs"]},
        }

    g = 9.80665  # gravitational acceleration [m/s2]
    fields = {}
    for layer, top, bottom in ("upper", 0.0, boundary), ("lower", boundary, surface):
        part = columns.between(top, bottom)
        q, u, v = (part.sample(values[name], **ends[name]) for name in "quv")
        water = q * part.thickness / g  # [kg/m2]
        fields[f"s_{layer}"] = water.sum(axis=0)
        fields[f"fx_{layer}"] = (u * water).sum(axis=0)  # [kg m-1 s-1]
        fields[f"fy_{layer}"] = (v * water).sum(axis=0)

    correction = None
    if "tcw" in values:
        # Calculate column water instead of column water vapour
        correction = values["tcw"] / (fields["s_upper"] + fields["s_lower"])
        fields = {name: field * correction for name, field in fields.items()}

    fields |= {"evap": values["evap"], "precip": values["precip"]}
    coords = {name: data[name] for name in ("latitude", "longitude", "time")}
    dims = ("latitude", "longitude")
    return xr.Dataset({name: (dims, fields[name]) for name in VARIABLES}, coords), correction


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
