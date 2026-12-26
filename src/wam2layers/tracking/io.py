import datetime as pydt
import logging
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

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
        n_roll = in_bbox.argmin().item()  # first false value
        ds_rolled = ds.roll(longitude=-n_roll, roll_coords=True)
        in_bbox = (ds_rolled.longitude < east) | (ds_rolled.longitude > west)
        return ds_rolled.sel(longitude=in_bbox, latitude=slice(north, south))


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


def load_grid(config: Config) -> DatasetCoordinates:
    """Return the coordinates of the input in the tracking domain."""
    filename = input_path(config.tracking_start_date, config.preprocessed_data_folder)
    with read_or_retry(filename) as ds:
        # With a variable next to the coordinates, latitude always comes before longitude
        grid = ds[["s_lower"]].isel(time=0, drop=True)
        if config.tracking_domain:
            grid = select_subdomain(grid, str(config.tracking_domain))
        return grid.load().coords


@lru_cache(maxsize=3)  # a timestep can be in two intervals: three times in the input
def read_input(filename: str, time: str, bbox: str | None) -> dict[str, np.ndarray]:
    """Read all variables at one time in the input. The lower layer comes first."""
    logger.debug(f"Loading input at time {time} from {filename}")
    with read_or_retry(filename) as ds:
        ds = ds.sel(time=time).squeeze()
        if bbox is not None:
            ds = select_subdomain(ds, bbox)

        data = {name: ds[name].values for name in ["precip", "evap"]}
        for name in ["s", "fx", "fy"]:
            data[name] = np.stack(
                [ds[f"{name}_lower"].values, ds[f"{name}_upper"].values]
            )
    return data


def load_data(t: CfDateTime, config: Config, name: str) -> np.ndarray:
    """Return a variable at time t, interpolated between the times in the input.

    Precipitation and evaporation are not interpolated, because they are averages over
    the interval that ends at their time label. So use the value at the end.

    Don't modify the result in place: the input stays in memory for the next timesteps.
    """

    def read(time):
        filename = input_path(time, config.preprocessed_data_folder)
        domain = str(config.tracking_domain) if config.tracking_domain else None
        return read_input(filename, time.strftime("%Y-%m-%dT%H:%M:%S"), domain)[name]

    start = round_cftime(t, config.input_frequency, "floor")
    end = round_cftime(t, config.input_frequency, "ceil")
    if t == end or name in ["precip", "evap"]:
        return read(end)
    return read(start) + (t - start) / (end - start) * (read(end) - read(start))


def load_tagging_region(config: Config, grid: DatasetCoordinates) -> xr.DataArray:
    """Return the tagging region on the grid of the input: 1 inside, and 0 outside.

    The region is a bounding box, a shapefile or a netCDF file. In a netCDF file it can
    move: then it also has a time dimension.
    """
    region = config.tagging_region
    if not isinstance(region, Path):
        west, south, east, north = region
        lat, lon = grid["latitude"], grid["longitude"]
        in_lat = (south <= lat) & (lat <= north)
        if west <= east:
            in_lon = (west <= lon) & (lon <= east)
        else:  # across the antimeridian
            in_lon = (west <= lon) | (lon <= east)
        return xr.where(in_lat & in_lon, 1, 0)

    if region.suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = create_mask(xr.Dataset(coords=grid), region)
        logger.info("Writing mask to debug folder.")
        (config.output_folder / "debug").mkdir(exist_ok=True)
        mask.to_dataset().to_netcdf(
            config.output_folder / "debug" / "tagging_region.nc"
        )
        return mask

    mask = xr.open_dataarray(region)
    if config.tracking_domain is not None:
        mask = select_subdomain(mask, str(config.tracking_domain))
    try:
        xr.align(mask, xr.Dataset(coords=grid), join="exact")
    except ValueError as exc:
        raise ValueError(f"{region} has another grid than the input.") from exc
    return mask.transpose(..., "latitude", "longitude")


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
    accumulated: dict[str, np.ndarray],
    s_track: np.ndarray,
    grid: DatasetCoordinates,
    t_previous: CfDateTime,
    t: CfDateTime,
    config: Config,
) -> None:
    """Write the output accumulated between the previous output time and t.

    Also write the tracked moisture at time t, for a restart.
    """
    # TODO: add back (and cleanup) coordinates and units
    path = output_path(t, config)
    logger.info(f"{t} - Writing output to file {path}")

    s_track_lower, s_track_upper = s_track.astype("float32")
    variables = {
        "s_track_upper_restart": s_track_upper,
        "s_track_lower_restart": s_track_lower,
        **accumulated,
    }
    dims = ("latitude", "longitude")
    output = xr.Dataset({k: (dims, v) for k, v in variables.items()}, coords=grid)
    output = output.assign_coords({"time": t}).expand_dims(dim="time")

    for var in output.data_vars:
        output[var].attrs.update(DATA_ATTRIBUTES[str(var)])

    add_bounds(output)
    output["time_bnds"] = (("time", "bnds"), np.array([[t_previous, t]]))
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
