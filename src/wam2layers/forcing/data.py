"""ForcingData: the moisture and its fluxes in each layer, with precipitation and
evaporation, at any time. See wam2layers.forcing for the functions that make it."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import stores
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
from wam2layers.model.grid import Grid, face_fluxes
from wam2layers.model.state import StepForcing
from wam2layers.utils.calendar import CfDateTime, round_cftime

logger = logging.getLogger(__name__)

LAYERED, SURFACE = ["s", "fx", "fy"], ["precip", "evap"]

Read = Callable[[CfDateTime], xr.Dataset]  # the data at one of the input times


class ForcingData:
    """The forcing data at any time, read or made when it is asked for.

    Each method that changes it (crop, save) returns new forcing data, so they chain:

        forcing.crop(bbox).save(folder, config).at(time)

    Arguments:
        read: gives the data at one of the input times, with a layer dimension
        input_frequency: the time between the input times, such as "1h"
        strict: whether a problem in the data is an error, or a warning
    """

    def __init__(self, read: Read, input_frequency: str, strict: bool = True):
        self.read, self.input_frequency, self.strict = read, input_frequency, strict
        self._inputs: dict = {}  # the fields at the last input times, as numpy
        self._between: dict = {}  # the fields at the last times between them

    def __repr__(self):
        return f"ForcingData(every {self.input_frequency})"

    def input_times(self, t: CfDateTime) -> tuple[CfDateTime, CfDateTime]:
        """The input times before and after t; both t if it is an input time."""
        return (
            round_cftime(t, self.input_frequency, "floor"),
            round_cftime(t, self.input_frequency, "ceil"),
        )

    def at(self, t: CfDateTime) -> xr.Dataset:
        """The forcing data at time t, interpolated linearly between input times."""
        t0, t1 = self.input_times(t)
        before = self.read(t0)
        if t0 == t1:
            return before
        weight = (t - t0) / (t1 - t0)
        return before + weight * (self.read(t1) - before)

    # What a model step needs: numpy arrays, with the fluxes through the sides of
    # the grid cells. Only the last few times are kept: reading can be costly.

    def fields(self, t: CfDateTime, grid: Grid, *names: str) -> list[np.ndarray]:
        """These fields at time t, interpolated linearly; s, fx and fy per layer."""
        t0, t1 = self.input_times(t)
        for t_input in {t0, t1} - self._inputs.keys():
            self._inputs[t_input] = self._input_fields(t_input, grid)
        # A step across an input time needs three: substeps looks at both ends
        # before the step reads them again.
        self._inputs = dict(list(self._inputs.items())[-3:])
        weight = 0 if t0 == t1 else (t - t0) / (t1 - t0)
        before, after = self._inputs[t0], self._inputs[t1]
        if t not in self._between:
            self._between = dict(list(self._between.items())[-2:])
        fields = self._between.setdefault(t, {})
        for n in set(names) - fields.keys():
            fields[n] = before[n] + weight * (after[n] - before[n])
        return [fields[n] for n in names]

    def during(self, start: CfDateTime, end: CfDateTime, grid: Grid) -> StepForcing:
        """The forcing during one model step, forward or backward in time.

        The states at both ends, in the order of time; the fluxes, precipitation and
        evaporation halfway.
        """
        [s_start] = self.fields(start, grid, "s")
        fluxes = self.fields(start + (end - start) / 2, grid, "fx", "fy")
        surface = self.fields(start + (end - start) / 2, grid, *SURFACE)
        [s_end] = self.fields(end, grid, "s")
        s0, s1 = (s_start, s_end) if start < end else (s_end, s_start)
        return StepForcing(s0, s1, *fluxes, *surface)

    def _input_fields(self, t: CfDateTime, grid: Grid) -> dict[str, np.ndarray]:
        ds = self.read(t)
        check_input(ds, f"the forcing data at {t}", self.strict)
        at_sides = "fx_east" in ds
        ds = ds.rename({k: v for k, v in AT_SIDES.items() if k in ds})
        s, fx, fy = (ds[n].transpose("layer", ...).values for n in LAYERED)
        fx, fy = face_fluxes(fx, fy, grid, at_sides)
        return {"s": s, "fx": fx, "fy": fy} | {n: ds[n].values for n in SURFACE}

    # Forcing data from forcing data

    def crop(self, bbox: str | None) -> "ForcingData":
        """The forcing data in a part of the domain: "west, south, east, north"."""
        if bbox is None:
            return self
        read = self.read
        return ForcingData(
            lambda t: select_subdomain(read(t), bbox),
            self.input_frequency,
            self.strict,
        )

    def save(self, folder: str | Path, config: Config) -> "ForcingData":
        """Pass the forcing data on, and keep each day of it in a folder.

        The first time a day is asked for, all its input times (in the forcing period
        of the config) are made and written to one file, so that tracking backward
        writes whole days too. A day that is in the folder already is read from
        there, unless forcing_data.overwrite is set. The files say which settings made
        them (stores.SETTINGS).
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        made, current, read = set(), {}, self.read

        def at(t: CfDateTime) -> xr.Dataset:
            filename = day_path(t, folder)
            if filename not in current:
                current.clear()
                if Path(filename).exists() and (
                    filename in made or not config.forcing_data.overwrite
                ):
                    current[filename] = from_two_layers(open_day(filename, config))
                else:
                    times = day_times(t, config) or [t]
                    ds = xr.concat(
                        [read(ti).expand_dims(time=[ti]) for ti in times], "time"
                    )
                    write_day(ds, filename, config)
                    made.add(filename)
                    current[filename] = ds
            day = current[filename]
            if t not in day.indexes["time"]:  # outside the forcing period: not kept
                return read(t)
            return day.sel(time=t).drop_vars("time")

        return ForcingData(at, self.input_frequency, self.strict)


# One file per day, in a folder or on a server


def day_path(date: CfDateTime, folder: Path | str) -> str:
    return f"{folder}/{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def daily_files(open_day: Callable[[str], xr.Dataset], folder: str) -> Read:
    """Read the forcing data from one file per day; only the last day is kept."""
    current = {}

    def at(t: CfDateTime) -> xr.Dataset:
        filename = day_path(t, folder)
        if filename not in current:
            current.clear()
            current[filename] = from_two_layers(open_day(filename))
        return current[filename].sel(time=t).drop_vars("time")

    return at


def open_day(filename: str, config: Config | None, bbox: str | None = None):
    """Read one day from a folder or a URL, and check how it was made."""
    if stores.is_url(filename):
        ds = stores.read_url(filename, lambda ds: forcing_variables(ds, bbox), check)
    else:
        ds = forcing_variables(stores.open_file(filename), bbox)
    if config is not None:
        stores.check_settings(
            ds, filename, config.forcing_settings(), config.strict_input_checks
        )
    return ds


def day_times(day: CfDateTime, config: Config) -> list[CfDateTime]:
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


def write_day(ds: xr.Dataset, filename: str, config: Config) -> None:
    """Check the forcing data of one day, and write it to a file."""
    for t in ds.indexes["time"]:
        source = f"the forcing data for {t}"
        check_input(ds.sel(time=t), source, config.strict_input_checks)
    if config.forcing_data.layer_boundaries is None:
        ds = to_two_layers(ds)
    for var in set(PREPROCESSED_DATA_ATTRIBUTES) & set(ds.variables):
        ds[var].attrs.update(PREPROCESSED_DATA_ATTRIBUTES[var])
    ds.attrs[stores.SETTINGS] = json.dumps(config.forcing_settings())
    logger.info(f"Writing the forcing data to {filename}")
    stores.write_file(ds, filename)


def forcing_variables(ds: xr.Dataset, bbox: str | None = None) -> xr.Dataset:
    """Keep only the variables that the tracking uses, in a part of the domain."""
    names = LAYERED + SURFACE + list(AT_SIDES)
    names += [n for name in LAYERED + list(AT_SIDES) for n in two_layer_names(name)]
    ds = ds[[n for n in names if n in ds]]
    return ds if bbox is None else select_subdomain(ds, bbox)


def check(ds: xr.Dataset, filename: str) -> None:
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


def select_subdomain(ds: xr.Dataset, bbox: str):
    """Limit the data to a subdomain."""
    west, south, east, north = [float(p) for p in bbox.split(", ")]
    if west < east:
        return ds.sel(
            longitude=slice(west, east),  # -180 to 180
            latitude=slice(north, south),  # 90 - -90 (decreasing)
            drop=True,
        )
    # Roll the first longitude that's NOT in the bbox to the front, so that all
    # longitudes that ARE in the bbox are contiguous.
    in_bbox = (ds.longitude < east) | (ds.longitude > west)
    n_roll = in_bbox.argmin("longitude").item()  # first false value
    ds_rolled = ds.roll(longitude=-n_roll, roll_coords=True)
    in_bbox = (ds_rolled.longitude < east) | (ds_rolled.longitude > west)
    return ds_rolled.sel(longitude=in_bbox, latitude=slice(north, south))
