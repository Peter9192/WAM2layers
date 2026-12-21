"""General preprocessing routine."""

import warnings
from itertools import pairwise, product
from multiprocessing.pool import Pool
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.checks import check_input
from wam2layers.config import Config
from wam2layers.datasets import raw_data
from wam2layers.preprocessing import logger
from wam2layers.preprocessing.xarray_append import append_to_netcdf
from wam2layers.reference.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.tracking.io import ForcingData, forcing_variables, tracking_domain
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import add_bounds
from wam2layers.utils.layers import to_two_layers
from wam2layers.utils.profiling import Profiler


def get_input_dates(config: Config) -> xr.CFTimeIndex:
    """Dates for pre-processing."""
    return xr.date_range(
        start=config.preprocess_start_date,
        end=config.preprocess_end_date,
        freq=config.input_frequency,
        calendar=config.calendar,
        use_cftime=True,
    ).round("1min")  # round to whole minutes: avoids leap(micro)seconds


def prep_experiment(config_file: str | Path, dataset: str):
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

    config.preprocessed_data_folder.mkdir(parents=True, exist_ok=True)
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
        parallel_preprocess(day_groups, dataset, config)
    else:  # Process the data sequentially
        profile = Profiler()
        for datetimes in day_groups.values():
            preprocess(datetimes, dataset, config, profile)
        logger.info(f"Preprocessing complete. {profile.summary()}")


def slabs(level_data: xr.Dataset, surface_data: xr.Dataset) -> xr.Dataset:
    """Return q, u and v in each slab of air, and the pressure at its top and bottom.

    Model levels give the pressure difference over each level (dp), from the top down.
    A pressure level stands for the air between the midpoints to the levels above and
    below it. Levels below the surface get no thickness. The air between the lowest
    level and the surface is split halfway, and the lower half gets the values at the
    surface (qs, us, vs). Above the highest level, the humidity decreases to 0 at the
    top of the atmosphere; that adds as much as half the air up to that level, so the
    highest level reaches halfway up.
    """
    if "dp" in level_data:
        bottom = level_data["dp"].cumsum("level")
        return level_data.assign(top=bottom - level_data["dp"], bottom=bottom)

    ps = surface_data["ps"]
    levels = level_data.sortby("level")  # in Pa, from the top down
    p = levels["level"]
    below = np.minimum(p.shift(level=-1).fillna(np.inf), ps)  # next level, or surface
    bottom = (p + below) / 2
    top = bottom.shift(level=1).fillna(p[0] / 2)
    above = p < ps
    surface = xr.Dataset(
        {
            "q": surface_data["qs"],
            "u": surface_data["us"],
            "v": surface_data["vs"],
            "top": bottom.where(above).max("level"),
            "bottom": ps,
        }
    ).expand_dims(level=[np.inf])
    levels = levels.assign(top=top.where(above, ps), bottom=bottom.where(above, ps))
    return xr.concat([levels, surface], "level")


def move_negative_moisture(cwv: xr.DataArray) -> tuple[xr.DataArray, float]:
    """Move negative moisture in each column to the level below, keeping the total.

    Why: ERA5 has slightly negative humidity in a few places, mostly in the upper
    troposphere (in the Eiffel example, 0.02% of the cells at model level 80). Summed
    into two thick layers that cancels out, but with thin layers a layer can hold
    negative moisture. The tracking takes the tracked part of the moisture in a cell
    as tracked / total moisture; with a total that is negative or close to 0, that
    part becomes huge, and moving it creates moisture from nothing (with one layer per
    model level, 4.3% of the tracked moisture in four days; 0.3% after this fix).

    Going from the top down, a level with negative moisture is set to 0, and the
    deficit is taken from the level below. Whatever is left at the bottom is set to 0;
    that is the only part that changes the column total.

    Arguments:
        cwv: moisture in each level in kg/m2, with the levels from the top down

    Returns:
        the moisture without negative values, and the total moved in kg/m2
    """
    values = cwv.transpose("level", ...).values.copy()
    moved = 0.0
    for k in range(len(values) - 1):
        deficit = np.minimum(values[k], 0)
        values[k] -= deficit
        values[k + 1] += deficit
        moved -= deficit.sum()
    values[-1] = np.maximum(values[-1], 0)
    fixed = cwv.transpose("level", ...).copy(data=values).transpose(*cwv.dims)
    return fixed, moved


def integrate_layers(input_data: xr.Dataset, config: Config) -> xr.Dataset:
    """Integrate the input data for one time vertically into layers.

    Without `layer_boundaries` in the config, there are two layers, split at
    `level_layer_boundary` or at the pressure given by `pressure_boundary_factor` and
    `pressure_boundary_offset`.

    Returns:
        Dataset with the states and the fluxes in each layer, rain and evaporation
    """
    input_data = shift_longitude(input_data)
    input_data = input_data.sortby("latitude", ascending=False)  # CMIP starts south
    surface_data = input_data.drop_dims("level")
    level_data = input_data.drop_vars(surface_data.data_vars)

    ps = surface_data["ps"]
    level_data = slabs(level_data, surface_data)
    top, bottom = level_data["top"], level_data["bottom"]
    dp = level_data.get("dp", bottom - top)  # model levels give it, without rounding

    # Calculate column water vapour
    g = 9.80665  # gravitational acceleration [m/s2]
    cwv = level_data["q"] * dp / g  # (kg/m2)
    cwv, moved = move_negative_moisture(cwv)
    if moved > 0:
        logger.debug(
            f"Moved {moved:.3g} kg m-2 of negative humidity to the level below, "
            f"summed over the grid ({moved / float(cwv.sum()):.2g} of all moisture)."
        )

    if "tcw" in surface_data:
        # Calculate column water instead of column water vapour
        correction = surface_data["tcw"] / cwv.sum(dim="level")
        cw = correction * cwv  # column water (kg/m2)
        logger.debug(
            "Total column water correction:\n"
            "    ratio total column water / computed integrated water vapour\n"
            f"    mean over grid for this timestep {correction.mean().item():.4f}"
        )
    else:  # Fluxes will be calculated based on the column water vapour
        cw = cwv

    # Which part of each level belongs to each layer, from the bottom up
    if config.layer_boundaries is None and config.level_type == "model_levels":
        upper = dp["level"] <= config.level_layer_boundary
        weights = [~upper, upper]
    else:
        # The part of the pressure range of the level that is in the layer, so that the
        # layers change smoothly with the surface pressure
        if config.layer_boundaries is None:
            factor, offset = (
                config.pressure_boundary_factor,
                config.pressure_boundary_offset,
            )
            boundaries = [factor * ps + offset]
        else:
            boundaries = [b * ps for b in config.layer_boundaries]
        edges = [ps, *boundaries, 0 * ps]
        weights = [
            (np.minimum(bottom, below) - np.maximum(top, above)).clip(0)
            / dp.where(dp > 0, 1)
            for below, above in pairwise(edges)
        ]

    def integrate(wind=1, side=lambda field: field):
        """Sum the moisture, or the moisture flux, over the levels of each layer."""
        layers = [(side(wind) * side(cw * w)).sum("level") for w in weights]
        return xr.concat(layers, "layer")

    u, v = level_data["u"], level_data["v"]
    if config.face_fluxes:
        # The wind and the moisture at the east and the south side of each cell, level
        # by level. The last column and row get the first; that is only used if the
        # grid is periodic.
        def east(field):
            return (field + field.roll(longitude=-1)) / 2

        def south(field):
            return (field + field.roll(latitude=-1)) / 2

        fluxes = {"fx_east": integrate(u, east), "fy_south": integrate(v, south)}
    else:
        fluxes = {"fx": integrate(u), "fy": integrate(v)}

    # The states, and the eastward and northward moisture fluxes
    ds = (
        xr.Dataset(
            {
                name: flux.assign_attrs(units="kg m-1 s-1")
                for name, flux in fluxes.items()
            }
            | {
                "s": integrate().assign_attrs(units="kg m-2"),
                "evap": surface_data["evap"],
                "precip": surface_data["precip"],
            }
        )
        .expand_dims("time")
        .astype("float32")
        .transpose("time", "layer", ...)
    )
    add_bounds(ds)

    ds.attrs.update(input_data.attrs)
    return ds


def on_the_fly(config: Config, dataset: str = "era5") -> ForcingData:
    """Return the forcing data, integrated from the raw data when it is needed.

    This gives the same as preprocessing first and reading the files (io.from_disk),
    without the files: integrate_layers already rounds to float32, as in the files.

        sim = Simulation(on_the_fly(config, "era5"), config)
    """
    bbox = tracking_domain(config)
    raw = raw_data(dataset, config.filename_template, config)

    def at(t: CfDateTime) -> xr.Dataset:
        ds = integrate_layers(raw(t), config)
        return forcing_variables(ds.isel(time=0, drop=True), bbox)

    return at


def preprocess(
    datetimes: xr.CFTimeIndex,
    dataset: str,
    config: Config,
    profile: Profiler,
):
    """Preprocess one day of input data and write it to a file.

    Args:
        datetimes: Which datetimes have to be extracted.
        dataset: the name of the dataset, a key of datasets.DATASETS
        config: The WAM2layers configuration
        profile: measures the time and memory of reading, calculating and writing
    """
    raw = raw_data(dataset, config.filename_template, config)
    for i, datetime in enumerate(datetimes):
        is_new_day = i == 0
        logger.info(datetime)
        with profile("reading"):
            input_data = raw(datetime)
        with profile("calculating"):
            ds = integrate_layers(input_data, config).load()
            source = f"the preprocessed data for {datetime}"
            check_input(ds.isel(time=0), source, config.strict_input_checks)
            if config.layer_boundaries is None:
                ds = to_two_layers(ds)
            for var in set(PREPROCESSED_DATA_ATTRIBUTES) & set(ds.variables):
                ds[var].attrs.update(PREPROCESSED_DATA_ATTRIBUTES[var])

        # Save preprocessed data
        filename = f"{datetime.strftime('%Y-%m-%d')}_fluxes_storages.nc"
        output_path = config.preprocessed_data_folder / filename

        with profile("writing"):
            if is_new_day:
                comp = dict(zlib=True, complevel=1)
                encoding = {var: comp for var in ds.data_vars}
                time_encoding = {"units": "seconds since 1900-01-01"}
                encoding["time"] = time_encoding
                ds.to_netcdf(
                    output_path, unlimited_dims=["time"], mode="w", encoding=encoding
                )

            else:
                append_to_netcdf(output_path, ds, expanding_dim="time")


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
    day_groups: dict[int, xr.CFTimeIndex], dataset: str, config: Config
):
    """Preprocess WAM2layers with parallel processes.

    The output data will be written per day, so we can split up the preprocessing
    over multiple processes where each process analyses one day of data and writes
    away the result.

    This preprocessor will be a lot more memory and CPU intensive, but will speed
    up preprocessing significantly.
    """
    pool = Pool(config.parallel_processes)
    args = product(day_groups.values(), (dataset,), (config,), (Profiler(),))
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
