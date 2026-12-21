"""The output of a run: writing it, with its attributes, and reading it back to restart."""

import datetime as pydt
import logging

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.conventions.bounds import add_bounds
from wam2layers.conventions.layers import from_two_layers, to_two_layers
from wam2layers.conventions.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, round_cftime

logger = logging.getLogger(__name__)


def output_path(date: CfDateTime, config: Config):
    output_dir = config.output_data
    mode = "backtrack" if config.tracking_direction == "backward" else "forwardtrack"
    return f"{output_dir}/{mode}_{date.strftime('%Y-%m-%dT%H-%M')}.nc"


def restart_state(config: Config) -> np.ndarray:
    """Return the tracked moisture at the end of a previous run, [L, M, N]."""
    backward = config.tracking_direction == "backward"
    start = config.tracking_end_date if backward else config.tracking_start_date
    previous = xr.open_dataset(output_path(start, config)).isel(time=0)
    return from_two_layers(previous).s_track_restart.transpose("layer", ...).values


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


def write_output(
    output: xr.Dataset,
    t: CfDateTime,
    config: Config,
) -> None:
    # TODO: add back (and cleanup) coordinates and units
    if config.forcing_data.layer_boundaries is None:
        output = to_two_layers(output)
    path = output_path(t, config)
    config.output_data.mkdir(parents=True, exist_ok=True)
    logger.info(f"{t} - Writing output to file {path}")

    output = output.assign_coords({"time": t})
    output = output.expand_dims(dim="time")

    for var in output.data_vars:
        output[var].attrs.update(DATA_ATTRIBUTES[str(var)])

    add_bounds(output)
    add_time_bounds(output, t, config)
    output.attrs = get_main_attrs(output.attrs, config)

    comp = dict(zlib=True, complevel=1)
    encoding = {var: comp for var in output.data_vars}
    time_encoding = {"units": "seconds since 1900-01-01"}  # TODO: check cftime output
    encoding["time"] = time_encoding
    encoding["time_bnds"] = time_encoding

    for var in output.data_vars:
        if var != "time_bnds":
            output[var] = output[var].astype("float32")
    output.to_netcdf(path, encoding=encoding)
