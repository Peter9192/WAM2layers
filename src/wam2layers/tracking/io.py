import logging
import time
import traceback
from collections.abc import Sequence
from copy import deepcopy
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapefile
import shapely
import xarray as xr

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, cut_period, round_cftime
from wam2layers.utils.grid import add_bounds, in_one_piece

logger = logging.getLogger(__name__)

PREFIX = {"backward": "backtrack", "forward": "forwardtrack"}  # of the output files
USE_CFTIME = xr.coders.CFDatetimeCoder(use_cftime=True)  # for other calendars


def input_path(date: CfDateTime, input_dir: Path):
    return f"{input_dir}/{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def fully_load_and_detach(ds: xr.Dataset) -> xr.Dataset:
    """Force all variables into memory and detach from OPeNDAP/netCDF backend."""
    # Extract data variables with explicit dimension names
    loaded_vars = {var: (ds[var].dims, ds[var].values) for var in ds.data_vars}

    # Extract coords similarly (some coords are multi-dimensional)
    loaded_coords = {
        coord: (ds.coords[coord].dims, ds.coords[coord].values) for coord in ds.coords
    }
    return xr.Dataset(data_vars=loaded_vars, coords=loaded_coords, attrs=ds.attrs)


def in_box(grid: xr.Dataset, box: Sequence[float]) -> tuple[xr.DataArray, xr.DataArray]:
    """Return which rows and which columns are in a box.

    Arguments:
        grid: any data with a latitude and longitude
        box: west, south, east and north [degrees]. If west is larger than east, the box
            crosses the antimeridian
    """
    west, south, east, north = box
    after_west, before_east = west <= grid["longitude"], grid["longitude"] <= east
    if west <= east:
        in_longitude = after_west & before_east
    else:  # across the antimeridian
        in_longitude = after_west | before_east
    return (south <= grid["latitude"]) & (grid["latitude"] <= north), in_longitude


def select_domain(ds: xr.Dataset, domain: Sequence[float] | None) -> xr.Dataset:
    """Limit the data to a box (west, south, east, north), or use all data if it is None.

    All neighbouring columns come next to each other, also if there is no domain and the
    antimeridian splits the data in two. Otherwise the tracking would remove the tag on both
    sides of the split.
    """
    if domain is not None:
        in_latitude, in_longitude = in_box(ds, domain)
        ds = ds.sel(latitude=in_latitude, longitude=in_longitude)
    return in_one_piece(ds)


def read_shapefile(file: str | Path, grid: xr.Dataset) -> xr.DataArray:
    """Return which part of each grid cell is inside the first shape in a file, from 0 to 1.

    Arguments:
        file: the shapefile, with latitudes and longitudes
        grid: any data with the latitude and longitude of the grid cells
    """
    shape = shapely.geometry.shape(shapefile.Reader(file).shape(0))
    latitude, longitude = grid["latitude"].values, grid["longitude"].values
    half_y = abs(latitude[1] - latitude[0]) / 2
    half_x = (longitude[1] - longitude[0]) % 360 / 2
    x, y = np.meshgrid(longitude, latitude)
    cells = shapely.box(x - half_x, y - half_y, x + half_x, y + half_y)
    inside = shapely.area(shapely.intersection(cells, shape)) / shapely.area(cells)
    dims = ["latitude", "longitude"]
    return xr.DataArray(inside, {d: grid[d] for d in dims}, dims, "tagging_region")


def load_region(region: str | Path | Sequence[float], grid: xr.Dataset) -> xr.DataArray:
    """Return the tagging region on the grid of the input: 1 inside, and 0 outside.

    Arguments:
        region: a netCDF file, a shapefile, or a box (west, south, east, north). In a netCDF
            file it can move: then it also has a time dimension
        grid: the input of the tracking, or any data with the same latitude and longitude. A
            netCDF file can be larger than this, but not smaller
    """
    if not isinstance(region, str | Path):
        in_latitude, in_longitude = in_box(grid, region)
        return xr.where(in_latitude & in_longitude, 1, 0)
    if Path(region).suffix == ".shp":
        return read_shapefile(region, grid)
    mask = xr.open_dataarray(region)
    try:
        return mask.sel(latitude=grid.latitude, longitude=grid.longitude)
    except KeyError as error:
        raise ValueError(f"{region} has another grid than the input.") from error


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
                decode_times=USE_CFTIME,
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


@lru_cache(maxsize=6)
def _load_slice_with_cache(filename, time, subset: str, domain: tuple | None = None):
    """Load data slice from file."""
    variables = {
        "fluxes": ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"],
        "states": ["s_upper", "s_lower"],
    }[subset]

    logger.debug(f"Loading {subset} at time {time} from {filename}")

    ds = read_or_retry(filename)
    ds = ds.sel(time=time).drop_vars("time").squeeze()
    ds = ds[variables]

    return fully_load_and_detach(select_domain(ds, domain))


def load_slice(t: CfDateTime, subset: str, config: Config) -> xr.Dataset:
    filename = input_path(t, config.preprocessed_data_folder)
    time = t.strftime("%Y-%m-%dT%H:%M:%S")
    domain = config.tracking_domain

    # Avoid modifying the cached slice!
    slice = _load_slice_with_cache(filename, time, subset, domain)
    return deepcopy(slice)


def load_data(t: CfDateTime, config: Config, subset: str = "fluxes") -> xr.Dataset:
    """Load the states at t, or the average fluxes in the interval of the input around t.

    States are interpolated. For the horizontal fluxes, we have the values at the start and
    end of the interval, and use the mean. Precipitation and evaporation are averages over the
    interval that ends at their time label already, so use the value at the end.
    """
    t0 = round_cftime(t, config.input_frequency, "floor")
    t1 = round_cftime(t, config.input_frequency, "ceil")

    if t == t0 or t == t1:
        return load_slice(t, subset, config)

    da0 = load_slice(t0, subset, config)
    da1 = load_slice(t1, subset, config)
    if subset == "fluxes":
        return ((da0 + da1) / 2).assign(da1[["precip", "evap"]])
    return da0 + (t - t0) / (t1 - t0) * (da1 - da0)


def output_path(output_folder: str | Path, direction: str, time: CfDateTime) -> Path:
    """Return the name of an output file: after the direction, and the time where it ends."""
    return Path(output_folder) / f"{PREFIX[direction]}_{time:%Y-%m-%dT%H-%M}.nc"


def write_output(output: xr.Dataset, output_folder: str | Path) -> None:
    """Write the output of `track` to a file, with the names that these files have always had.

    Arguments:
        output: from `track`, with input from `read_input`. Its attributes are also in the file
        output_folder: it is created if it doesn't exist
    """
    direction = output.attrs["direction"]
    period = [output.start.item(), output.end.item()]
    output = output.drop_vars(["start", "end"])
    lower, upper = (output.isel(layer=i, drop=True) for i in [0, 1])
    if direction == "backward":
        period = period[::-1]  # it ends at the earliest time
        # All water evaporates into the lower layer
        fields = {"e_track": lower.found, "tagged_precip": output.tagged}
    else:
        fields = {
            "p_track_lower": lower.found,
            "p_track_upper": upper.found,
            "tagged_evap": output.tagged,
        }
    fields |= {
        "losses": output.left_domain + output.lost,
        "lost": output.lost,
        "gains": output.gained,
        "flux_factor": output.flux_factor,
        "s_track_lower_restart": lower.in_atmosphere,
        "s_track_upper_restart": upper.in_atmosphere,
    }

    ds = xr.Dataset(fields).astype("float32").expand_dims(time=period[1:])
    for name in ds.data_vars:
        ds[name].attrs = DATA_ATTRIBUTES[name]
    ds = add_bounds(ds)
    ds["time_bnds"] = (["time", "bnds"], [period])
    ds.attrs = output.attrs | {
        "title": f"WAM2Layers {direction}tracking output file",
        "history": f"created on {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} using wam2layers "
        f"version {__version__}; ",
        "source": f"Moisture tracking applied to {output.attrs['input']}",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    }

    encoding = {name: {"zlib": True, "complevel": 8} for name in ds.data_vars}
    for name in ["time", "time_bnds"]:
        encoding[name] = {"units": "seconds since 1900-01-01"}
    file = output_path(output_folder, direction, period[1])
    file.parent.mkdir(exist_ok=True, parents=True)
    ds.to_netcdf(file, encoding=encoding)
    logger.info(f"Wrote {file}")


def list_output(
    output_folder: str | Path,
    direction: str,
    start: CfDateTime,
    end: CfDateTime,
    frequency: str,
) -> list[Path]:
    """Return the names of the output files of a run, in the order of the tracking."""
    periods = cut_period(start, end, frequency)
    if direction == "backward":
        times = [first for first, _ in reversed(periods)]
    else:
        times = [last for _, last in periods]
    return [output_path(output_folder, direction, time) for time in times]


def read_output(file: str | Path) -> xr.Dataset:
    """Return the output in a file, as `track` gave it.

    Use `combine` to add up several files. The output is also the `previous` of `track`, to
    continue from there.
    """
    with xr.open_dataset(file, decode_times=USE_CFTIME) as ds:
        ds = ds.load()
    period = sorted(ds.time_bnds.values[0])  # backward, it ends at the earliest time
    ds = ds.isel(time=0, drop=True)
    nothing = xr.zeros_like(ds.losses)
    # Files of older versions don't have these. There, what is lost is part of left_domain
    lost = ds.get("lost", nothing)
    flux_factor = ds.get("flux_factor", nothing * np.nan)

    if "e_track" in ds:
        direction, tagged, found = "backward", ds.tagged_precip, [ds.e_track, nothing]
    else:
        direction, tagged = "forward", ds.tagged_evap
        found = [ds.p_track_lower, ds.p_track_upper]
    in_atmosphere = [ds.s_track_lower_restart, ds.s_track_upper_restart]
    layers = {"dim": "layer", "coords": "minimal", "compat": "override"}
    output = xr.Dataset(
        {
            "tagged": tagged,
            "found": xr.concat(found, **layers),
            "left_domain": ds.losses - lost,
            "lost": lost,
            "gained": ds.gains,
            "in_atmosphere": xr.concat(in_atmosphere, **layers),
            "flux_factor": flux_factor,
        },
        attrs=ds.attrs | {"direction": direction},
    )
    return output.assign_coords(
        layer=["lower", "upper"], start=period[0], end=period[1]
    )
