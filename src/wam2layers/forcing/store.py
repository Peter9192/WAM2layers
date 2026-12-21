"""Forcing data: made from raw data, kept in a store, read from a store.

Forcing data is a function of time that gives a dataset with the moisture and its
fluxes in each layer, with precipitation and evaporation (ForcingData). The functions
here make one from another, so a workflow is a composition of a few of them:

    data = integrated(raw_data(...), config)  # on the fly
    data = open_store("./forcing/eiffel", config)  # a folder, or a URL
    data = save(data, "./forcing/eiffel", config)  # passes it on, keeps a copy
    data = crop(data, bbox)  # the tracking domain

A store is a folder (or URL) with one netCDF file per day. It says in its attributes
which settings made it, and opening it with other settings is an error.
"""

import json
import logging
import os
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.conventions.checks import check_input
from wam2layers.conventions.layers import (
    AT_SIDES,
    from_two_layers,
    to_two_layers,
    two_layer_names,
    with_layers,
)
from wam2layers.conventions.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.datasets import RawData
from wam2layers.forcing.integrate import integrate_layers
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.monitoring import log_once

logger = logging.getLogger(__name__)


LAYERED, SURFACE = ["s", "fx", "fy"], ["precip", "evap"]
SETTINGS = "wam2layers_forcing_settings"  # the attribute that says how it was made


def day_path(date: CfDateTime, input_dir: Path | str) -> str:
    return f"{input_dir}/{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def select_subdomain(ds: xr.Dataset, bbox: str):
    """Limit the data to a subdomain."""
    west, south, east, north = [float(p) for p in bbox.split(", ")]
    if west < east:
        return ds.sel(
            longitude=slice(west, east),  # -180 to 180
            latitude=slice(north, south),  # 90 - -90 (decreasing)
            drop=True,
        )
    else:
        # Need to roll coordinates to maintain a continuous longitude
        # Roll the first lon that's NOT in the bbox to the front of the array
        # That way, all values that ARE in the bbox, must be contiguous.
        in_bbox = (ds.longitude < east) | (ds.longitude > west)
        n_roll = in_bbox.argmin("longitude").item()  # first false value
        ds_rolled = ds.roll(longitude=-n_roll, roll_coords=True)
        in_bbox = (ds_rolled.longitude < east) | (ds_rolled.longitude > west)
        return ds_rolled.sel(longitude=in_bbox, latitude=slice(north, south))


def check_values(ds: xr.Dataset, filename: str) -> None:
    """Raise an error if the data can't be right.

    If a connection breaks while downloading, the netCDF library can return random
    values instead of an error.
    """
    ds = with_layers(ds)
    total_moisture = ds.s.sum("layer")  # about 0.1 to 80 kg/m2
    valid = (total_moisture > 0.001) & (total_moisture < 1000)
    for name in ["fx", "fy"]:
        valid &= (abs(ds[name]) < 1e5).all("layer")  # kg/m/s, strong is about 1e3
    for name in ["precip", "evap"]:
        valid &= abs(ds[name]) < 1  # kg/m2/s, that is 3600 mm per hour
    time = ds.indexes["time"]  # these are only numbers if the attributes got lost
    valid_time = isinstance(time, xr.CFTimeIndex) and time.is_monotonic_increasing
    if not (valid.all() and valid_time and valid.size > 0):
        raise OSError(f"Invalid values in {filename}. The file or download is damaged.")


def forcing_variables(ds: xr.Dataset, bbox: str | None) -> xr.Dataset:
    """Keep only the variables that the tracking uses, in the tracking domain."""
    names = LAYERED + SURFACE + list(AT_SIDES)
    names += [n for name in LAYERED + list(AT_SIDES) for n in two_layer_names(name)]
    ds = ds[[n for n in names if n in ds]]
    return ds if bbox is None else select_subdomain(ds, bbox)


def open_file(filename: str, bbox: str | None) -> xr.Dataset:
    """Open a file with preprocessed data for one day."""
    ds = xr.open_dataset(
        filename,
        engine="netcdf4",
        cache=False,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )
    return forcing_variables(ds, bbox)


def download_day(filename: str, bbox: str | None) -> xr.Dataset:
    """Download all data for one day from a server, and try again if it fails."""
    max_retries = 8  # ~ 4 minutes maximum
    for n in range(max_retries + 1):
        try:
            logger.debug(f"Downloading {filename}")
            with open_file(filename, bbox) as ds:
                ds.load()
            check_values(ds, filename)
            return ds
        # Servers fail in many ways, e.g. with IndexError for random values in time
        except (IndexError, OSError, RuntimeError, ValueError) as exc:
            if n == max_retries:
                raise
            delay = 0.5 * 2**n * np.random.uniform(1, 2)  # seconds
            logger.warning(
                f"Downloading {filename} failed ({exc}). Trying again in {delay:.0f} "
                f"seconds ({max_retries - n} tries remaining)."
            )
            time.sleep(delay)


ForcingData = Callable[[CfDateTime], xr.Dataset]


def integrated(raw: RawData, config: Config) -> ForcingData:
    """Return the forcing data, integrated from the raw data when it is asked for.

    integrate_layers rounds to float32, as in the files, so this gives exactly the
    same as reading a store made from the same raw data.
    """

    def at(t: CfDateTime) -> xr.Dataset:
        ds = integrate_layers(raw(t), config.forcing_data)
        return forcing_variables(ds.isel(time=0, drop=True), None)

    return at


def crop(forcing_data: ForcingData, bbox: str | None) -> ForcingData:
    """Return the forcing data in a part of the domain."""
    if bbox is None:
        return forcing_data
    return lambda t: select_subdomain(forcing_data(t), bbox)


def check_settings(ds: xr.Dataset, where: str, config: Config) -> None:
    """Raise an error if forcing data was made with other settings than the config.

    With strict_input_checks: false, this is a warning. Data that doesn't say how it
    was made (such as the data on 4TU, made before this was kept) is accepted.
    """
    if SETTINGS not in ds.attrs:
        log_once(logger, f"{where} doesn't say which settings made it.")
        return
    stored, expected = json.loads(ds.attrs[SETTINGS]), config.forcing_settings()
    if stored == expected:
        return
    differences = [
        f"{section}.{name}: {stored[section].get(name)} in the store, "
        f"{expected[section].get(name)} in the config"
        for section in expected
        for name in expected[section].keys() | stored.get(section, {}).keys()
        if stored.get(section, {}).get(name) != expected[section].get(name)
    ]
    msg = (
        f"{where} was made with other settings:\n    " + "\n    ".join(differences)
    ) + "\nSet overwrite: true in forcing_data to make it again."
    if config.strict_input_checks:
        raise ValueError(msg + " Or set strict_input_checks: false to use it anyway.")
    warnings.warn(msg)


def daily_files(location: str, open_day) -> ForcingData:
    """Return the forcing data at any input time, from one file per day.

    Only the day of the last time asked for is kept in memory.
    """
    current = {}

    def at(t: CfDateTime) -> xr.Dataset:
        filename = day_path(t, location)
        if filename not in current:
            current.clear()
            current[filename] = from_two_layers(open_day(filename))
        return current[filename].sel(time=t).drop_vars("time")

    return at


def open_store(
    location: str | Path, config: Config, bbox: str | None = None
) -> ForcingData:
    """Read the forcing data from a store: a folder, or a URL (OPeNDAP).

    Arguments:
        location: the folder or the URL
        config: its forcing settings are compared with those of the store
        bbox: read only this part of the domain; from a server, only this part is
            downloaded
    """
    location = str(location)
    remote = location.startswith("http")

    def open_day(filename):
        ds = download_day(filename, bbox) if remote else open_file(filename, bbox)
        check_settings(ds, filename, config)
        return ds

    return daily_files(location, open_day)


def input_times(day: CfDateTime, config: Config) -> list[CfDateTime]:
    """The input times of a day, in the forcing period of the config."""
    start, end = config.forcing_period
    first = type(day)(day.year, day.month, day.day, calendar=day.calendar)
    times = xr.date_range(
        start=first,
        end=first + pd.Timedelta("1D"),
        freq=config.raw_data.input_frequency,
        calendar=config.raw_data.calendar,
        use_cftime=True,
        inclusive="left",
    )
    return [t for t in times if start <= t <= end]


def save(forcing_data: ForcingData, store: str | Path, config: Config) -> ForcingData:
    """Pass the forcing data on, and keep each day of it in a store.

    The first time a day is asked for, all its input times (in the forcing period of
    the config) are made and written to one file, so that tracking backward writes
    whole days too. A day that is in the store already is read from there, unless
    forcing_data.overwrite is set. Each file is written under a temporary name and
    renamed when it is complete, so a store never has half days.
    """
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    made, current = set(), {}

    def at(t: CfDateTime) -> xr.Dataset:
        filename = day_path(t, store)
        if filename not in current:
            current.clear()
            if Path(filename).exists() and (
                filename in made or not config.forcing_data.overwrite
            ):
                ds = open_file(filename, None)
                check_settings(ds, filename, config)
                current[filename] = from_two_layers(ds)
            else:
                times = input_times(t, config) or [t]
                ds = xr.concat(
                    [forcing_data(ti).expand_dims(time=[ti]) for ti in times], "time"
                )
                write_day(ds, filename, config)
                made.add(filename)
                current[filename] = ds
        day = current[filename]
        if t not in day.indexes["time"]:  # outside the forcing period: not kept
            return forcing_data(t)
        return day.sel(time=t).drop_vars("time")

    return at


def write_day(ds: xr.Dataset, filename: str, config: Config) -> None:
    """Check the forcing data of one day, and write it to a file."""
    for t in ds.indexes["time"]:
        source = f"the forcing data for {t}"
        check_input(ds.sel(time=t), source, config.strict_input_checks)
    if config.forcing_data.layer_boundaries is None:
        ds = to_two_layers(ds)
    for var in set(PREPROCESSED_DATA_ATTRIBUTES) & set(ds.variables):
        ds[var].attrs.update(PREPROCESSED_DATA_ATTRIBUTES[var])
    ds.attrs[SETTINGS] = json.dumps(config.forcing_settings())
    encoding = {var: dict(zlib=True, complevel=1) for var in ds.data_vars}
    encoding["time"] = {"units": "seconds since 1900-01-01"}
    logger.info(f"Writing the forcing data to {filename}")
    ds.to_netcdf(f"{filename}.tmp", encoding=encoding, unlimited_dims=["time"])
    os.replace(f"{filename}.tmp", filename)


def tracking_domain(config: Config) -> str | None:
    """Return the tracking domain as the bounding box that select_subdomain takes."""
    return str(config.tracking_domain) if config.tracking_domain else None
