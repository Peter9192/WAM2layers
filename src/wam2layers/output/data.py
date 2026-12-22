"""OutputData: the output of a run, in memory, in a folder, or on a server."""

import datetime as pydt
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__, stores
from wam2layers.config import Config
from wam2layers.conventions.bounds import add_bounds
from wam2layers.conventions.layers import from_two_layers, to_two_layers
from wam2layers.conventions.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, round_cftime

logger = logging.getLogger(__name__)


def add_time_bounds(ds: xr.Dataset, t: CfDateTime, config: Config):
    """Compute the time bounds and add them to the output dataset.

    The first and the last period can be shorter than the output frequency.
    """
    dt = pd.Timedelta(config.output_frequency)
    if config.tracking_direction == "forward":
        previous = round_cftime(t, config.output_frequency, "ceil") - dt
        previous = max(previous, config.tracking_start_date)
    else:
        previous = round_cftime(t, config.output_frequency, "floor") + dt
        previous = min(previous, config.tracking_end_date)
    ds["time_bnds"] = (("time", "bnds"), np.array(((previous, t),)))


def get_main_attrs(attrs: dict, config: Config):
    """Create the main dataset attributes, including appending to the history."""
    new_history = (
        f"created on {pydt.datetime.now(pydt.UTC):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}; "
    )
    new_attrs = {
        "title": f"WAM2Layers {config.tracking_direction}tracking output file",
        "history": (
            new_history + attrs["history"] if "history" in attrs else new_history
        ),
        "source": (
            "Moisture tracking applied to original data; "
            f"{attrs.get('source', 'UNKNOWN')}"
        ),
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
        "WAM2Layers_config": config.to_string(),
    }

    return new_attrs


def formatted(output: xr.Dataset, t: CfDateTime, config: Config) -> xr.Dataset:
    """The output at time t as it is written: with attributes, time and bounds."""
    if config.forcing_data.layer_boundaries is None:
        output = to_two_layers(output)
    output = output.assign_coords({"time": t}).expand_dims(dim="time")
    for var in output.data_vars:
        output[var].attrs.update(DATA_ATTRIBUTES[str(var)])
    add_bounds(output)
    add_time_bounds(output, t, config)
    output.attrs = get_main_attrs(output.attrs, config)
    for var in output.data_vars:
        if var != "time_bnds":
            output[var] = output[var].astype("float32")
    return output


def direction_of(config: Config) -> str:
    """The word in the names of the output files: backtrack or forwardtrack."""
    return "backtrack" if config.tracking_direction == "backward" else "forwardtrack"


def file_name(t: CfDateTime, direction: str) -> str:
    """The name of the output file at time t."""
    return f"{direction}_{t.strftime('%Y-%m-%dT%H-%M')}.nc"


class OutputData:
    """The output of a run: what happened to the tracked moisture, per output time.

    Iterate over it for (time, dataset) in the order of the run, or ask for one time
    with at(t). Output from a run is made as the run goes, once: at(t) continues the
    run up to t. Output in a folder can be read in any order.

    Arguments:
        items: gives (time, dataset) for each output time
        direction: backtrack or forwardtrack, as in the file names
        read: gives the dataset at an output time, if it is in a folder
    """

    def __init__(
        self,
        items: Callable[[], Iterator[tuple[CfDateTime, xr.Dataset]]],
        direction: str,
        read: Callable[[CfDateTime], xr.Dataset] | None = None,
    ):
        self.items, self.direction, self.read = items, direction, read
        self._run = None

    def __repr__(self):
        return f"OutputData({self.direction})"

    def __iter__(self) -> Iterator[tuple[CfDateTime, xr.Dataset]]:
        return self.items()

    def at(self, t: CfDateTime) -> xr.Dataset:
        """The output at one of the output times."""
        if self.read is not None:
            return self.read(t)
        self._run = self._run or iter(self)
        for time, ds in self._run:
            if time == t:
                return ds
        raise KeyError(f"No output at {t}, or the run went past it already.")

    def save(self, folder: str | Path) -> "OutputData":
        """Write each output time to a file in a folder; returns the output there."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output will be written to {folder.absolute()}.")
        for t, ds in self:
            path = folder / file_name(t, self.direction)
            logger.info(f"{t} - Writing output to file {path}")
            stores.write_file(ds, path)
        return open_folder(folder, self.direction)


def open_folder(folder: str | Path, direction: str) -> OutputData:
    """The output in a folder, of a run in this direction (backtrack, forwardtrack)."""
    folder = Path(folder)

    def read(t):
        with stores.open_file(folder / file_name(t, direction)) as ds:
            return ds.load()

    def items():
        for path in sorted(folder.glob(f"{direction}_*.nc")):
            with stores.open_file(path) as ds:
                ds = ds.load()
            yield ds.indexes["time"][0], ds

    return OutputData(items, direction, read)


def open_url(url: str, direction: str, times: list[CfDateTime]) -> OutputData:
    """The output on a server (OPeNDAP), at these output times."""

    def read(t):
        return stores.read_url(f"{url}/{file_name(t, direction)}")

    return OutputData(lambda: ((t, read(t)) for t in times), direction, read)


def download(
    url: str, folder: str | Path, direction: str, times: list[CfDateTime]
) -> OutputData:
    """Copy the output at these times from a server to a folder."""
    return open_url(url, direction, times).save(folder)


def restart_state(config: Config) -> np.ndarray:
    """The tracked moisture at the end of a previous run, in output_data, [L, M, N]."""
    backward = config.tracking_direction == "backward"
    start = config.tracking_end_date if backward else config.tracking_start_date
    previous = open_folder(config.output_data, direction_of(config)).at(start)
    previous = from_two_layers(previous.isel(time=0))
    return previous.s_track_restart.transpose("layer", ...).values
