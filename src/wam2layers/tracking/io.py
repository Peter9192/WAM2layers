import logging
import time
import traceback
from datetime import datetime as pydt
from datetime import timezone
from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr

from wam2layers import __version__
from wam2layers.config import BoundingBox, Config
from wam2layers.preprocessing.utils import add_bounds
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime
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


def open_preprocessed(filename: str, bbox: Optional[str] = None) -> xr.Dataset:
    """Open a file with preprocessed data, for (part of) the grid."""
    ds = read_or_retry(filename)
    return ds if bbox is None else select_subdomain(ds, bbox)


def load_tagging_region(region, grid: xr.Dataset, output_folder: Path) -> xr.DataArray:
    """Return the fraction of each grid cell that is in the region, possibly in time.

    Arguments:
        region: bounding box, or path to a netCDF file or a shapefile
        grid: dataset with the latitude and longitude of the tracking domain
        output_folder: a mask that is made from a shapefile is also written here
    """
    if not isinstance(region, Path):
        return _mask_from_bbox(BoundingBox(*region), grid)

    if region.suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = create_mask(grid, region)
        logger.info("Writing mask to debug folder.")
        (output_folder / "debug").mkdir(exist_ok=True)
        mask.to_dataset().to_netcdf(output_folder / "debug" / "tagging_region.nc")
        return mask

    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    mask = xr.open_dataarray(region, decode_times=coder)
    if mask.shape[-2:] != (grid.latitude.size, grid.longitude.size):
        # The nearest, because coordinates may differ by a rounding error
        mask = mask.sel(
            latitude=grid.latitude, longitude=grid.longitude, method="nearest"
        )
    return mask


def _mask_from_bbox(bbox: BoundingBox, grid: xr.Dataset) -> xr.DataArray:
    lat, lon = grid["latitude"], grid["longitude"]
    lat_in_bbox = (bbox.south <= lat) & (lat <= bbox.north)
    if bbox.west <= bbox.east:
        lon_in_bbox = (bbox.west <= lon) & (lon <= bbox.east)
    else:  # crosses the antimeridian
        lon_in_bbox = (bbox.west <= lon) | (lon <= bbox.east)
    return (lat_in_bbox & lon_in_bbox).astype(float)


def get_main_attrs(attrs: dict, config: Config):
    """Create the main dataset attributes, including appending to the history."""
    new_history = (
        f"created on {pydt.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}; "
    )
    new_attrs = {
        "title": f"WAM2Layers {config.tracking_direction}tracking output file",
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
    t_previous: CfDateTime,
    t: CfDateTime,
    config: Config,
) -> None:
    """Write what was accumulated between two moments."""
    path = output_path(t, config)
    logger.info(f"{t} - Writing output to file {path}")

    output = output.assign_coords({"time": t})
    output = output.expand_dims(dim="time")

    for var in output.data_vars:
        output[var].attrs.update(DATA_ATTRIBUTES[str(var)])

    add_bounds(output)
    output["time_bnds"] = (("time", "bnds"), np.array(((t_previous, t),)))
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
