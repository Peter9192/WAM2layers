import logging
import time
import traceback
from copy import deepcopy
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, cut_period, round_cftime
from wam2layers.utils.grid import add_bounds
from wam2layers.utils.shapefile_mask import create_mask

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
def _load_slice_with_cache(filename, time, subset: str, bbox: str | None = None):
    """Load data slice from file."""
    variables = {
        "fluxes": ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"],
        "states": ["s_upper", "s_lower"],
    }[subset]

    logger.debug(f"Loading {subset} at time {time} from {filename}")

    ds = read_or_retry(filename)
    ds = ds.sel(time=time).drop_vars("time").squeeze()
    ds = ds[variables]

    if bbox is not None:
        ds = select_subdomain(ds, bbox)

    return fully_load_and_detach(ds)


def load_slice(t: CfDateTime, subset: str, config: Config) -> xr.Dataset:
    filename = input_path(t, config.preprocessed_data_folder)
    time = t.strftime("%Y-%m-%dT%H:%M:%S")
    domain = str(config.tracking_domain) if config.tracking_domain else None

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


def load_tagging_region(config: Config, t: CfDateTime | None = None):
    if config.tagging_region.suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        ds = xr.open_dataset(next(config.preprocessed_data_folder.glob("*.nc")))
        tagging_region = create_mask(ds, config.tagging_region)
        logger.info("Writing mask to debug folder.")
        (config.output_folder / "debug").mkdir(exist_ok=True)
        tagging_region.to_dataset().to_netcdf(
            config.output_folder / "debug" / "tagging_region.nc"
        )
    else:
        tagging_region = xr.open_dataarray(config.tagging_region)

    if config.tracking_domain is not None:
        tagging_region = select_subdomain(tagging_region, str(config.tracking_domain))

    if t is not None:
        return tagging_region.sel(time=t, method="nearest")
    return tagging_region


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
