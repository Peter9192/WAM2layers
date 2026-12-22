"""Forcing data: the moisture and its fluxes in each layer, with precipitation and
evaporation, at any time. What the tracking runs on.

Make it with one of these functions, not with ForcingData itself:

    forcing = open_folder("./forcing_data")  # a store made before
    forcing = open_url("https://opendap.4tu.nl/thredds/dodsC/...", config)
    forcing = download(url, "./forcing_data", config)  # a copy of the forcing period
    forcing = from_atmosphere(atmosphere, config)  # preprocessing, when asked for
    forcing = from_config(config)  # as forcing_data in the config says

    forcing.at(time)  # the data at any time, interpolated between input times
    forcing.crop(bbox).save(folder, config)  # each gives forcing data again

A store is a folder (or URL) with one netCDF file per day. It says in its attributes
which settings made it; opening it with a config that has other settings is an error.
"""

import logging
from multiprocessing.pool import Pool
from pathlib import Path

import xarray as xr

from wam2layers import stores
from wam2layers.atmosphere import AtmosphereData
from wam2layers.atmosphere import from_config as atmosphere_from_config
from wam2layers.config import Config
from wam2layers.forcing.data import ForcingData, daily_files, open_day
from wam2layers.forcing.layers import to_layers
from wam2layers.utils.monitoring import Profiler

logger = logging.getLogger(__name__)

__all__ = [
    "ForcingData",
    "download",
    "from_atmosphere",
    "from_config",
    "open_folder",
    "open_url",
    "preprocess",
]


def open_folder(
    folder: str | Path, config: Config | None = None, bbox: str | None = None
) -> ForcingData:
    """The forcing data in a folder.

    Arguments:
        folder: the store, with one file per day
        config: its settings are compared with those of the store; without it, the
            input frequency comes from the store
        bbox: read only this part of the domain
    """
    folder = str(folder)
    if config is None:
        first = stores.open_file(min(Path(folder).glob("*.nc")))
        settings = stores.stored_settings(first)
        if settings is None:
            raise ValueError(f"{folder} doesn't say how it was made: give a config.")
        frequency, strict = settings["raw_data"]["input_frequency"], True
    else:
        frequency = config.raw_data.input_frequency
        strict = config.strict_input_checks
    read = daily_files(lambda filename: open_day(filename, config, bbox), folder)
    return ForcingData(read, frequency, strict)


def open_url(url: str, config: Config, bbox: str | None = None) -> ForcingData:
    """The forcing data on a server (OPeNDAP); only bbox is downloaded, day by day."""
    read = daily_files(lambda filename: open_day(filename, config, bbox), str(url))
    return ForcingData(
        read, config.raw_data.input_frequency, config.strict_input_checks
    )


def download(url: str, folder: str | Path, config: Config) -> ForcingData:
    """Copy the forcing period of the config from a server to a folder."""
    forcing = open_url(url, config).save(folder, config)
    for t in days(config):
        forcing.at(t)
    return open_folder(folder, config)


def from_atmosphere(atmosphere: AtmosphereData, config: Config) -> ForcingData:
    """Make the forcing data from the atmosphere data, when it is asked for.

    The data is rounded to float32, as in the files, so this gives exactly the same
    as reading a store made from the same atmosphere data.
    """
    model_levels = config.raw_data.level_type == "model_levels"

    def at(t):
        return to_layers(atmosphere.at(t), config.forcing_data, model_levels)

    return ForcingData(at, config.raw_data.input_frequency, config.strict_input_checks)


def source(config: Config, bbox: str | None = None) -> ForcingData:
    """The forcing data from its source in the config: atmosphere data, or a store."""
    source = config.forcing_data.source
    if source == "raw_data":
        return from_atmosphere(atmosphere_from_config(config), config)
    if stores.is_url(source):
        return open_url(str(source), config, bbox)
    return open_folder(source, config, bbox)


def from_config(config: Config) -> ForcingData:
    """The forcing data in the tracking domain, as forcing_data in the config says.

    From its source, and kept in the store if the config has one. The store gets the
    whole domain, so that other runs can use it too.
    """
    bbox = str(config.tracking_domain) if config.tracking_domain else None
    store = config.forcing_data.store
    if store:
        forcing = source(config).save(store, config)
    else:
        forcing = source(config, bbox)
    return forcing.crop(bbox)


def days(config: Config) -> list:
    """The first input time of each day in the forcing period."""
    start, end = config.forcing_period
    times = xr.date_range(
        start=start,
        end=end,
        freq=config.raw_data.input_frequency,
        calendar=config.raw_data.calendar,
        use_cftime=True,
    ).round("1min")  # round to whole minutes: avoids leap(micro)seconds
    first = {}
    for t in times:
        first.setdefault((t.year, t.month, t.day), t)
    return list(first.values())


def fill_day(config: Config, t) -> None:
    """Make the forcing data of the day of t, and keep it in the store."""
    logger.info(f"Preprocessing {t:%Y-%m-%d}")
    forcing = source(config).save(config.forcing_data.store, config)
    forcing.at(t)


def preprocess(config: Config) -> None:
    """Fill the store with the forcing data of the forcing period, without tracking."""
    if config.forcing_data.store is None:
        raise ValueError("Set forcing_data.store in the config, to keep the data in.")
    if config.forcing_data.parallel_preprocess:
        with Pool(config.forcing_data.parallel_processes) as pool:
            pool.starmap(fill_day, [(config, t) for t in days(config)])
        return
    profile = Profiler()
    for t in days(config):
        with profile("preprocessing"):
            fill_day(config, t)
    logger.info(f"Preprocessing complete. {profile.summary()}")
