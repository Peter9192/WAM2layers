import datetime as pydt
import logging
import time
import traceback
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers import __version__
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import CfDateTime, round_cftime
from wam2layers.utils.grid import add_bounds, get_grid_info, in_one_piece
from wam2layers.utils.logging import log_once
from wam2layers.utils.shapefile_mask import create_mask

logger = logging.getLogger(__name__)

# Output variables with the moisture that is found again in each layer, and what is tagged.
# Evaporation only comes from the lower layer
OUTPUT_NAMES = {
    "backward": {"found": ["e_track"], "tagged": "tagged_precip"},
    "forward": {"found": ["p_track_lower", "p_track_upper"], "tagged": "tagged_evap"},
}


def input_path(date: CfDateTime, input_dir: Path):
    return f"{input_dir}/{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def output_path(date: CfDateTime, output_dir: Path, direction: str):
    mode = "backtrack" if direction == "backward" else "forwardtrack"
    return f"{output_dir}/{mode}_{date.strftime('%Y-%m-%dT%H-%M')}.nc"


def select_subdomain(ds: xr.Dataset, bbox: tuple | None):
    """Limit the data to a subdomain, with all neighbouring columns next to each other.

    Without a subdomain, this still puts a region together that the antimeridian splits in
    two. Otherwise the tracking would remove the tag on both sides of the split.
    """
    if bbox is not None:
        west, south, east, north = bbox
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


def load_grid(
    date: CfDateTime, input_dir: Path, domain: tuple | None
) -> DatasetCoordinates:
    """Return the coordinates of the input of some day, in the tracking domain."""
    with read_or_retry(input_path(date, input_dir)) as ds:
        # With a variable next to the coordinates, latitude always comes before longitude
        grid = ds[["precip"]].isel(time=0, drop=True)
        return select_subdomain(grid, domain).load().coords


def load_restart(
    time: CfDateTime, output_dir: Path, direction: str, grid: DatasetCoordinates
) -> np.ndarray:
    """Return the tag in both layers at the end of an earlier run [kg per grid cell]."""
    ds = xr.open_dataset(output_path(time, output_dir, direction)).isel(time=0)
    tag = np.stack([ds.s_track_lower_restart.values, ds.s_track_upper_restart.values])
    area, _, _ = get_grid_info(xr.Dataset(coords=grid))
    return tag * area[:, None]


@lru_cache(maxsize=3)  # start and end of the interval, and the next one
def read_input(filename: str, time: str, domain: tuple | None) -> xr.Dataset:
    """Read all variables at one time in the input. The lower layer comes first.

    Don't modify the result: it stays in memory for the next interval.
    """
    logger.debug(f"Loading input at time {time} from {filename}")
    with read_or_retry(filename) as ds:
        ds = ds.sel(time=time).squeeze()
        ds = select_subdomain(ds, domain)
        if "fz" not in ds:  # made by an older version, with a variable per layer
            for name in ["s", "fx", "fy"]:
                ds[name] = xr.concat(
                    [ds[f"{name}_lower"], ds[f"{name}_upper"]], "layer"
                )
        names = ["precip", "evap", "s", "fx", "fy", "fz"]
        return ds[[name for name in names if name in ds]].load()


def get_intervals(
    start: CfDateTime, end: CfDateTime, input_frequency: str
) -> list[tuple[CfDateTime, CfDateTime]]:
    """Return the start and end of each interval of the input that we track.

    The first and last can be a part of an interval, if tracking starts or ends in between
    two times in the input.
    """
    first = round_cftime(start, input_frequency, "floor")
    times = xr.date_range(first, end, freq=input_frequency, use_cftime=True)
    return list(pairwise([start, *[t for t in times if start < t < end], end]))


def read_interval(
    start: CfDateTime,
    end: CfDateTime,
    input_dir: Path,
    input_frequency: str,
    domain: tuple | None,
    periodic: bool,
) -> dict:
    """Return the water at the start and end of an interval, and all that moves in between.

    See core.py for the names. All water is in kg per grid cell.
    """
    # The times in the input around this interval
    t0 = round_cftime(start, input_frequency, "floor")
    t1 = round_cftime(end, input_frequency, "ceil")
    before, after = (
        read_input(input_path(t, input_dir), t.strftime("%Y-%m-%dT%H:%M:%S"), domain)
        for t in [t0, t1]
    )

    if "fz" not in after:
        seconds = (t1 - t0).total_seconds()
        fx, fy, fz = use_older_input(before, after, seconds, periodic)
    else:
        fx, fy, fz = after.fx.values, after.fy.values, after.fz.values
        if np.isnan(fz).all():  # otherwise we would continue as if there is no wind
            raise ValueError(
                f"The transport between {t0} and {t1} is unknown, because the "
                f"preprocessing started at {t1}. Preprocess that day again with the "
                f"input data of {t0} available, or don't track before {t1}."
            )

    area, dy, dx = get_grid_info(after)
    area = area[:, None]

    def water_at(time):
        part = (time - t0) / (t1 - t0)
        s0, s1 = before.s.values, after.s.values
        return (s0 + part * (s1 - s0)) * area

    # The fluxes are averages over the interval of the input, per m or m2 and per second.
    # The vertical flux is missing at the edges. The tag is removed there anyway
    seconds = (end - start).total_seconds()
    return {
        "time_start": start,
        "time_end": end,
        "water_start": water_at(start),
        "water_end": water_at(end),
        "eastward": np.nan_to_num(fx) * dy * seconds,
        "northward": np.nan_to_num(fy) * dx * seconds,
        "downward": np.nan_to_num(fz) * area * seconds,
        "rain": after.precip.values * area * seconds,
        "evaporation": after.evap.values * area * seconds,
    }


def use_older_input(
    before: xr.Dataset, after: xr.Dataset, seconds: float, periodic: bool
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
    fx = (before.fx.values + after.fx.values) / 2
    fy = (before.fy.values + after.fy.values) / 2
    area, dy, dx = get_grid_info(after)
    fz, _ = calculate_fz(
        fx,
        fy,
        after.precip.values,
        after.evap.values,
        before.s.values,
        after.s.values,
        area=area[:, None],
        dy=dy,
        dx=dx,
        dt=seconds,
        periodic_x=periodic,
    )
    return fx, fy, fz


def load_tagging_region(
    region: Path | tuple,
    grid: DatasetCoordinates,
    domain: tuple | None,
    output_dir: Path,
) -> xr.DataArray:
    """Return the tagging region on the grid of the input: 1 inside, and 0 outside.

    The region is a bounding box, a shapefile or a netCDF file. In a netCDF file it can
    move: then it also has a time dimension. What we make of a shapefile is written to a
    debug folder in the output folder.
    """
    if not isinstance(region, str | Path):
        west, south, east, north = region
        lat, lon = grid["latitude"], grid["longitude"]
        in_lat = (south <= lat) & (lat <= north)
        if west <= east:
            in_lon = (west <= lon) & (lon <= east)
        else:  # across the antimeridian
            in_lon = (west <= lon) | (lon <= east)
        return xr.where(in_lat & in_lon, 1, 0)

    if Path(region).suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = create_mask(xr.Dataset(coords=grid), region)
        logger.info("Writing mask to debug folder.")
        (output_dir / "debug").mkdir(exist_ok=True)
        mask.to_dataset().to_netcdf(output_dir / "debug" / "tagging_region.nc")
        return mask

    mask = select_subdomain(xr.open_dataarray(region), domain)
    try:
        xr.align(mask, xr.Dataset(coords=grid), join="exact")
    except ValueError as exc:
        raise ValueError(f"{region} has another grid than the input.") from exc
    return mask.transpose(..., "latitude", "longitude")


def region_at(region: xr.DataArray, time: CfDateTime) -> np.ndarray:
    """Return the tagging region. If it moves, take the nearest time in the file."""
    if "time" in region.dims:
        region = region.sel(time=time, method="nearest")
    return region.values


def get_main_attrs(direction: str) -> dict[str, str]:
    """Return the attributes that describe an output file."""
    history = (
        f"created on {pydt.datetime.now(pydt.UTC):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}; "
    )
    return {
        "title": f"WAM2Layers {direction}tracking output file",
        "history": history,
        "source": "Moisture tracking applied to original data; UNKNOWN",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    }


def write_output(
    totals: dict[str, np.ndarray],
    tag: np.ndarray,
    grid: DatasetCoordinates,
    t_previous: CfDateTime,
    t: CfDateTime,
    output_dir: Path,
    direction: str,
    attributes: dict[str, str] | None = None,
) -> None:
    """Write the totals between the previous output time and t, in mm (kg m-2).

    Also write the tag at time t, for a restart. The input is in kg per grid cell, for both
    layers. The attributes are added to those that all output files have.
    """
    # TODO: add back (and cleanup) coordinates and units
    path = output_path(t, output_dir, direction)
    logger.info(f"{t} - Writing output to file {path}")

    names = OUTPUT_NAMES[direction]
    variables = {
        "s_track_upper_restart": tag[1],
        "s_track_lower_restart": tag[0],
        **dict(zip(names["found"], totals["found"])),
        names["tagged"]: totals["tagged"].sum(axis=0),
        "losses": (totals["left"] + totals["lost"]).sum(axis=0),
        "gains": totals["gained"].sum(axis=0),
    }
    area, _, _ = get_grid_info(xr.Dataset(coords=grid))
    dims = ("latitude", "longitude")
    output = xr.Dataset(
        {k: (dims, v / area[:, None]) for k, v in variables.items()}, coords=grid
    )
    output = output.assign_coords({"time": t}).expand_dims(dim="time")

    for var in output.data_vars:
        output[var].attrs.update(DATA_ATTRIBUTES[str(var)])

    add_bounds(output)
    output["time_bnds"] = (("time", "bnds"), np.array([[t_previous, t]]))
    output.attrs = get_main_attrs(direction) | (attributes or {})

    comp = dict(zlib=True, complevel=8)
    encoding = {var: comp for var in output.data_vars}
    time_encoding = {"units": "seconds since 1900-01-01"}  # TODO: check cftime output
    encoding["time"] = time_encoding
    encoding["time_bnds"] = time_encoding

    for var in output.data_vars:
        if var != "time_bnds":
            output[var] = output[var].astype("float32")
    output.to_netcdf(path, encoding=encoding)
