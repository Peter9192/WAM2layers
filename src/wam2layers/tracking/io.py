import logging
import time
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from betweentimes import Between
from lonbox import goes_around, mask, select

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.preprocessing.utils import add_bounds
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, round_cftime
from wam2layers.utils.shapefile_mask import create_mask

logger = logging.getLogger(__name__)


def input_path(date: CfDateTime, input_dir: Path):
    return f"{input_dir}/{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def output_path(date: CfDateTime, config: Config):
    output_dir = config.output_folder
    mode = "backtrack" if config.tracking_direction == "backward" else "forwardtrack"
    return f"{output_dir}/{mode}_{date.strftime('%Y-%m-%dT%H-%M')}.nc"


def read_or_retry(filename: str) -> xr.Dataset:
    """Read a file, retrying if it fails.

    Avoids spurious errors in decoding time when using OpenDAP

    Retry behaviour copied from xarray.backends.common.robust_getitem
    """
    max_retries = 8  # ~ 4 minutes maximum, so far always worked within 6 tries.
    initial_delay = 500  # milliseconds

    for n in range(max_retries + 1):
        try:
            return xr.open_dataset(
                filename,
                engine="netcdf4",
                cache=False,
                decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
            )
        except IndexError:
            if n == max_retries:
                raise
            base_delay = initial_delay * 2**n
            next_delay = base_delay + np.random.randint(base_delay)
            msg = (
                f"file read failed, waiting {next_delay} ms before trying again "
                f"({max_retries - n} tries remaining). {traceback.format_exc(limit=2, chain=False)}"
            )
            logger.debug(msg)
            time.sleep(1e-3 * next_delay)


def open_preprocessed(t: CfDateTime, config: Config) -> xr.Dataset:
    """Open the file with preprocessed data for time t, and select the tracking domain."""
    ds = read_or_retry(input_path(t, config.preprocessed_data_folder))
    if config.tracking_domain is not None:
        ds = select(ds, *config.tracking_domain, relabel=False)
    return ds


class PreprocessedData:
    """Reads fields for one moment, and keeps the last file open."""

    def __init__(self, config: Config):
        self.config = config
        self.filename = None
        self.ds = None

    def __call__(self, t: CfDateTime, variables: list[str]) -> dict[str, np.ndarray]:
        filename = input_path(t, self.config.preprocessed_data_folder)
        if filename != self.filename:
            if self.ds is not None:
                self.ds.close()
            self.ds = open_preprocessed(t, self.config)
            self.filename = filename
        logger.debug(f"Loading {variables} at time {t} from {filename}")
        fields = self.ds[variables].sel(time=t.strftime("%Y-%m-%dT%H:%M:%S")).squeeze("time")
        fields = fields.transpose("latitude", "longitude")
        return {name: fields[name].values.astype("float64") for name in variables}


def open_states(config: Config) -> Between:
    """Water storage [kg/m2] at any moment, as an array of (layer, latitude, longitude)."""
    data = PreprocessedData(config)

    def load(t):
        fields = data(t, ["s_upper", "s_lower"])
        return np.stack([fields["s_upper"], fields["s_lower"]])

    return Between(input_times(config), load)


def open_fluxes(config: Config) -> Between:
    """Fluxes at any moment, as a dictionary."""
    data = PreprocessedData(config)
    names = ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"]
    return Between(input_times(config), lambda t: data(t, names))


def input_times(config: Config) -> list[CfDateTime]:
    """The times of the preprocessed data that are needed for tracking."""
    return list(
        xr.date_range(
            round_cftime(config.tracking_start_date, config.input_frequency, "floor"),
            round_cftime(config.tracking_end_date, config.input_frequency, "ceil"),
            freq=config.input_frequency,
            use_cftime=True,
        )
    )


def load_grid(config: Config) -> dict[str, xr.DataArray]:
    """Latitude and longitude of the tracking domain."""
    with open_preprocessed(input_times(config)[0], config) as ds:
        if goes_around(ds) and not config.periodic_boundary:
            logger.warning(
                "The tracking domain goes around the world, but periodic_boundary is false: "
                "water that crosses the edge of the map is lost."
            )
        return {name: ds[name].load() for name in ("latitude", "longitude")}


def load_tagging_region(config: Config, grid) -> Callable[[CfDateTime], np.ndarray]:
    """Return a function that gives the tagging region on the tracking grid at any time."""
    region = config.tagging_region
    grid = xr.Dataset(coords=grid)
    if not isinstance(region, Path):
        field = mask(grid, *region)
    elif region.suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        field = create_mask(grid, region)
        logger.info("Writing mask to debug folder.")
        (config.output_folder / "debug").mkdir(exist_ok=True)
        field.to_dataset().to_netcdf(config.output_folder / "debug" / "tagging_region.nc")
    else:
        field = xr.open_dataarray(region)
        if config.tracking_domain is not None:
            field = select(field, *config.tracking_domain, relabel=False)

    field = field.transpose(..., "latitude", "longitude").load()
    if field.shape[-2:] != tuple(grid.sizes[name] for name in ("latitude", "longitude")):
        raise ValueError(f"The grid of {region} is not that of the preprocessed data.")
    if field.ndim == 2:
        return lambda t: field.values
    return lambda t: field.sel(time=t, method="nearest").values


def add_time_bounds(ds: xr.Dataset, t: CfDateTime, config: Config):
    """Compute the time bounds and add them to the output dataset."""
    dt = pd.Timedelta(config.output_frequency)
    if config.tracking_direction == "forward":
        ds["time_bnds"] = (("time", "bnds"), np.array(((t - dt, t),)))
    else:
        ds["time_bnds"] = (("time", "bnds"), np.array(((t + dt, t),)))


def get_main_attrs(attrs: dict, config: Config):
    """Create the main dataset attributes, including appending to the history."""
    new_history = (
        f"created on {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}; "
    )
    new_attrs = {
        "title": f"WAM2Layers {config.tracking_direction} tracking output file",
        "history": (
            new_history + attrs["history"] if "history" in attrs else new_history
        ),
        "source": (
            "Moisture tracking applied to original data; "
            f"{attrs['source'] if 'source' in attrs else 'UNKNOWN'}"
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
    path = output_path(t, config)
    logger.info(f"{t} - Writing output to file {path}")

    output = output.assign_coords({"time": t})
    output = output.expand_dims(dim="time")

    for var in output.data_vars:
        output[var].attrs.update(DATA_ATTRIBUTES[str(var)])

    add_bounds(output)
    add_time_bounds(output, t, config)
    output.attrs = get_main_attrs(output.attrs, config)

    comp = dict(zlib=True, complevel=8)
    encoding = {var: comp for var in output.data_vars}
    time_encoding = {"units": "seconds since 1900-01-01"}  # TODO: check cftime output
    encoding["time"] = time_encoding
    encoding["time_bnds"] = time_encoding

    for var in output.data_vars:
        if var != "time_bnds":
            output[var] = output[var].astype("float32")
    output.to_netcdf(path, encoding=encoding)
