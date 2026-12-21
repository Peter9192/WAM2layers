"""The workflows of the command line, as functions for scripts and notebooks.

Each is a composition of a few functions; see forcing/store.py for the forcing data.
"""

import logging
from multiprocessing.pool import Pool

import xarray as xr

from wam2layers.config import Config
from wam2layers.datasets import raw_data
from wam2layers.forcing import store
from wam2layers.forcing.store import ForcingData
from wam2layers.output import restart_state, write_output
from wam2layers.simulation import Simulation
from wam2layers.utils.monitoring import Profiler

logger = logging.getLogger(__name__)


def source(config: Config, bbox: str | None = None) -> ForcingData:
    """Return the forcing data from its source: the raw data, or a store."""
    if config.forcing_data.source == "raw_data":
        raw = config.raw_data
        return store.integrated(raw_data(raw.dataset, raw.location, raw), config)
    return store.open_store(config.forcing_data.source, config, bbox)


def forcing_data(config: Config) -> ForcingData:
    """Return the forcing data in the tracking domain, as the config says.

    From the source, and kept in the store if the config has one. The store gets the
    whole domain, so that other runs can use it too.
    """
    bbox = store.tracking_domain(config)
    keep = config.forcing_data.store
    data = source(config, None if keep else bbox)
    if keep:
        data = store.save(data, keep, config)
    return store.crop(data, bbox)


def track(config: Config, forcing: ForcingData | None = None) -> None:
    """Track moisture, and write the output.

    Arguments:
        config: the settings of the experiment
        forcing: by default, the forcing data as the config says
    """
    s_track = restart_state(config) if config.restart else None
    sim = Simulation(forcing or forcing_data(config), config, s_track=s_track)
    logger.info(f"Output will be written to {config.output_data.absolute()}.")
    for time, output in sim.run():
        with sim.profile("writing"):
            write_output(output, time, config)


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
    store.save(source(config), config.forcing_data.store, config)(t)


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
