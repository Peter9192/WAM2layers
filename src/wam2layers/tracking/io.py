import datetime as pydt
import logging
import time
import traceback
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.preprocessing.utils import add_bounds, log_once
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime, round_cftime
from wam2layers.utils.grid import get_grid_info, in_one_piece
from wam2layers.utils.shapefile_mask import create_mask

logger = logging.getLogger(__name__)

# Returns the input at one time, or more: a file, or `prepare` in one of the scripts
GetInput = Callable[[CfDateTime], xr.Dataset]
# Returns the same as numpy arrays, in the tracking domain
Read = Callable[[CfDateTime], dict[str, np.ndarray]]


def input_path(date: CfDateTime, input_dir: Path):
    return f"{input_dir}/{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def output_path(date: CfDateTime, config: Config):
    output_dir = config.output_folder
    mode = "backtrack" if config.tracking_direction == "backward" else "forwardtrack"
    return f"{output_dir}/{mode}_{date.strftime('%Y-%m-%dT%H-%M')}.nc"


def get_bbox(config: Config) -> str | None:
    """Return the tracking domain as text, or None to use all data."""
    return str(config.tracking_domain) if config.tracking_domain else None


def select_subdomain(ds: xr.Dataset, bbox: str | None):
    """Limit the data to a subdomain, with all neighbouring columns next to each other.

    Without a subdomain, this still puts a region together that the antimeridian splits in
    two. Otherwise the tracking would remove the tag on both sides of the split.
    """
    if bbox is not None:
        west, south, east, north = [float(p) for p in bbox.split(", ")]
        lon = ds.longitude
        if west < east:
            in_bbox = (west <= lon) & (lon <= east)
        else:  # across the antimeridian
            in_bbox = (west <= lon) | (lon <= east)
        ds = ds.sel(longitude=in_bbox, latitude=slice(north, south))  # decreasing
    return in_one_piece(ds)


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


def input_from_files(config: Config) -> GetInput:
    """Return a function that opens the preprocessed file with the input at some time."""
    return lambda time: read_or_retry(input_path(time, config.preprocessed_data_folder))


def load_grid(config: Config, get_input: GetInput | None = None) -> DatasetCoordinates:
    """Return the coordinates of the input in the tracking domain."""
    get_input = get_input or input_from_files(config)
    with get_input(config.tracking_start_date) as ds:
        # With a variable next to the coordinates, latitude always comes before longitude
        grid = ds[["precip"]].isel(time=0, drop=True)
        return select_subdomain(grid, get_bbox(config)).load().coords


@lru_cache(maxsize=3)  # start and end of the interval, and the next one
def read_input(
    time: CfDateTime, get_input: GetInput, bbox: str | None
) -> dict[str, np.ndarray]:
    """Read all variables at one time in the input. The lower layer comes first."""
    logger.debug(f"Loading input at time {time}")
    with get_input(time) as ds:
        ds = ds.sel(time=time.strftime("%Y-%m-%dT%H:%M:%S")).squeeze()
        ds = select_subdomain(ds, bbox)

        names = ["precip", "evap", "s", "fx", "fy", "fz"]
        data = {name: ds[name].values for name in names if name in ds}
        if "fz" not in ds:  # made by an older version, with a variable per layer
            for name in ["s", "fx", "fy"]:
                data[name] = np.stack(
                    [ds[f"{name}_lower"].values, ds[f"{name}_upper"].values]
                )
    return data


def get_interval(t: CfDateTime, input_frequency: str) -> tuple[CfDateTime, CfDateTime]:
    """Return the start and end of the interval of the input that contains time t."""
    start = round_cftime(t, input_frequency, "floor")
    end = round_cftime(t, input_frequency, "ceil")
    return start, end


def load_data(t: CfDateTime, read: Read, input_frequency: str, name: str) -> np.ndarray:
    """Return a variable at time t, interpolated between the times in the input.

    Precipitation and evaporation are not interpolated, because they are averages over
    the interval that ends at their time label. So use the value at the end.

    Don't modify the result in place: the input stays in memory for the next timesteps.
    """
    start, end = get_interval(t, input_frequency)
    before, after = read(start)[name], read(end)[name]
    if t == end or name in ["precip", "evap"]:
        return after
    return before + (t - start) / (end - start) * (after - before)


def load_transport(
    t: CfDateTime,
    read: Read,
    input_frequency: str,
    grid: DatasetCoordinates,
    periodic_x: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return how much water moves in the interval of the input that contains time t.

    These are averages: eastward and northward in both layers [kg m-1 s-1], and from the
    upper to the lower layer [kg m-2 s-1].
    """
    start, end = get_interval(t, input_frequency)
    before, after = read(start), read(end)

    if "fz" not in after:
        dt = (end - start).total_seconds()
        fx, fy, fz = use_older_input(before, after, grid, dt, periodic_x)
    else:
        fx, fy, fz = after["fx"], after["fy"], after["fz"]
        if np.isnan(fz).all():  # otherwise we would continue as if there is no wind
            raise ValueError(
                f"The transport between {start} and {end} is unknown, because the "
                f"preprocessing started at {end}. Preprocess that day again with the "
                f"input data of {start} available, or don't track before {end}."
            )

    # The vertical flux is missing at the edges. The tag is removed there anyway
    return np.nan_to_num(fx), np.nan_to_num(fy), np.nan_to_num(fz)


def use_older_input(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    grid: DatasetCoordinates,
    dt: float,
    periodic_x: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the transport for input that was preprocessed with an older version.

    It has fx and fy at the start and end of the interval instead of the average, and no
    vertical flux. This does the same as the preprocessing does now.
    """
    log_once(
        logger,
        "This input was made with an older version of WAM2layers, and doesn't have the "
        "vertical flux yet. It is now calculated during tracking, which is slower. This "
        "may stop working in a future version, so we recommend to preprocess your data "
        "again. See https://github.com/WAM2layers/WAM2layers/blob/main/CHANGELOG.md",
        level=logging.WARNING,
    )
    fx = (before["fx"] + after["fx"]) / 2
    fy = (before["fy"] + after["fy"]) / 2
    area, dy, dx = get_grid_info(xr.Dataset(coords=grid))
    fz, _ = calculate_fz(
        fx,
        fy,
        after["precip"],
        after["evap"],
        before["s"],
        after["s"],
        area=area[:, None],
        dy=dy,
        dx=dx,
        dt=dt,
        periodic_x=periodic_x,
    )
    return fx, fy, fz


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

    mask = select_subdomain(xr.open_dataarray(region), get_bbox(config))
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
