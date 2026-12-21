import datetime as pydt
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.checks import check_input
from wam2layers.config import BoundingBox, Config
from wam2layers.preprocessing.utils import add_bounds
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.tracking.core import Forcing, Grid, face_fluxes
from wam2layers.utils.calendar import CfDateTime, round_cftime
from wam2layers.utils.grid import get_grid_info
from wam2layers.utils.layers import (
    AT_SIDES,
    from_two_layers,
    to_two_layers,
    two_layer_names,
    with_layers,
)
from wam2layers.utils.regions import region_mask

logger = logging.getLogger(__name__)

LAYERED, SURFACE = ["s", "fx", "fy"], ["precip", "evap"]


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
        n_roll = in_bbox.argmin("longitude").item()  # first false value
        ds_rolled = ds.roll(longitude=-n_roll, roll_coords=True)
        in_bbox = (ds_rolled.longitude < east) | (ds_rolled.longitude > west)
        return ds_rolled.sel(longitude=in_bbox, latitude=slice(north, south))


def check_values(ds: xr.Dataset, filename: str) -> None:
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


def forcing_variables(ds: xr.Dataset, bbox: str | None) -> xr.Dataset:
    """Keep only the variables that the tracking uses, in the tracking domain."""
    names = LAYERED + SURFACE + list(AT_SIDES)
    names += [n for name in LAYERED + list(AT_SIDES) for n in two_layer_names(name)]
    ds = ds[[n for n in names if n in ds]]
    return ds if bbox is None else select_subdomain(ds, bbox)


def open_file(filename: str, bbox: str | None) -> xr.Dataset:
    """Open a file with preprocessed data for one day."""
    ds = xr.open_dataset(
        filename,
        engine="netcdf4",
        cache=False,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )
    return forcing_variables(ds, bbox)


def download_day(filename: str, bbox: str | None) -> xr.Dataset:
    """Download all data for one day from a server, and try again if it fails."""
    max_retries = 8  # ~ 4 minutes maximum
    for n in range(max_retries + 1):
        try:
            logger.debug(f"Downloading {filename}")
            with open_file(filename, bbox) as ds:
                ds.load()
            check_values(ds, filename)
            return ds
        # Servers fail in many ways, e.g. with IndexError for random values in time
        except (IndexError, OSError, RuntimeError, ValueError) as exc:
            if n == max_retries:
                raise
            delay = 0.5 * 2**n * np.random.uniform(1, 2)  # seconds
            logger.warning(
                f"Downloading {filename} failed ({exc}). Trying again in {delay:.0f} "
                f"seconds ({max_retries - n} tries remaining)."
            )
            time.sleep(delay)


ForcingData = Callable[[CfDateTime], xr.Dataset]


def daily_files(location: str, open_day) -> ForcingData:
    """Return the forcing data at any input time, from one file per day.

    Only the day of the last time asked for is kept in memory.
    """
    current = {}

    def at(t: CfDateTime) -> xr.Dataset:
        filename = input_path(t, location)
        if filename not in current:
            current.clear()
            current[filename] = open_day(filename)
        return from_two_layers(current[filename].sel(time=t).drop_vars("time"))

    return at


def from_disk(folder, bbox: str | None = None) -> ForcingData:
    """Read the forcing data from daily files in a folder."""
    return daily_files(folder, lambda filename: open_file(filename, bbox))


def from_url(url: str, bbox: str | None = None) -> ForcingData:
    """Download the forcing data a day at a time, e.g. with OPeNDAP."""
    return daily_files(url, lambda filename: download_day(filename, bbox))


def tracking_domain(config: Config) -> str | None:
    """Return the tracking domain as the bounding box that select_subdomain takes."""
    return str(config.tracking_domain) if config.tracking_domain else None


def forcing_data(config: Config) -> ForcingData:
    """Return the forcing data in the preprocessed data folder, on disk or a server."""
    location = str(config.preprocessed_data_folder)
    read = from_url if location.startswith("http") else from_disk
    return read(location, tracking_domain(config))


def restart_state(config: Config) -> np.ndarray:
    """Return the tracked moisture at the end of a previous run, [L, M, N]."""
    backward = config.tracking_direction == "backward"
    start = config.tracking_end_date if backward else config.tracking_start_date
    previous = xr.open_dataset(output_path(start, config)).isel(time=0)
    return from_two_layers(previous).s_track_restart.transpose("layer", ...).values


class Interpolation:
    """The forcing data, interpolated linearly to any time.

    Only the last three input times that were used are kept in memory.
    """

    def __init__(self, forcing_data: ForcingData, t: CfDateTime, config: Config):
        self.forcing_data, self.config = forcing_data, config
        self.times, self.interpolated = {}, {}
        t = round_cftime(t, config.input_frequency, "floor")
        first = self.read(t)
        self.coords = first.drop_vars("layer", errors="ignore").coords
        area, dy, dx = get_grid_info(first)
        shape = (first.sizes["latitude"], first.sizes["longitude"])
        self.grid = Grid.create(
            area[:, np.newaxis], dx, dy, shape, config.periodic_boundary
        )
        self.times[t] = self.fields(first)

    def read(self, t: CfDateTime) -> xr.Dataset:
        """Read and check the data at one of the input times."""
        ds = self.forcing_data(t)
        check_input(ds, f"the forcing data at {t}", self.config.strict_input_checks)
        self.at_sides = "fx_east" in ds
        return ds.rename({k: v for k, v in AT_SIDES.items() if k in ds})

    def at(self, t: CfDateTime, *names: str) -> list[np.ndarray]:
        """Return these fields at time t; "s", "fx" and "fy" for both layers."""
        t0 = round_cftime(t, self.config.input_frequency, "floor")
        t1 = round_cftime(t, self.config.input_frequency, "ceil")
        for t_input in {t0, t1} - self.times.keys():
            self.times[t_input] = self.fields(self.read(t_input))
        # A step across an input time needs three: substeps looks at both ends
        # before the step reads them again. Reading is costly on the fly.
        self.times = dict(list(self.times.items())[-3:])
        weight = 0 if t0 == t1 else (t - t0) / (t1 - t0)
        before, after = self.times[t0], self.times[t1]
        if t not in self.interpolated:  # only the last few times are needed again
            self.interpolated = dict(list(self.interpolated.items())[-2:])
        fields = self.interpolated.setdefault(t, {})
        for n in set(names) - fields.keys():
            fields[n] = before[n] + weight * (after[n] - before[n])
        return [fields[n] for n in names]

    def fields(self, ds: xr.Dataset) -> dict[str, np.ndarray]:
        """Return the fields at one input time, with the fluxes through the sides."""
        s, fx, fy = (ds[n].transpose("layer", ...).values for n in LAYERED)
        fx, fy = face_fluxes(fx, fy, self.grid, self.at_sides)
        return {"s": s, "fx": fx, "fy": fy} | {n: ds[n].values for n in SURFACE}

    def forcing(self, start: CfDateTime, end: CfDateTime) -> Forcing:
        """Return the atmosphere during a timestep, forward or backward in time."""
        [s_start] = self.at(start, "s")
        fluxes = self.at(start + (end - start) / 2, "fx", "fy", "precip", "evap")
        [s_end] = self.at(end, "s")
        s0, s1 = (s_start, s_end) if start < end else (s_end, s_start)
        return Forcing(s0, s1, *fluxes)


def load_tagging_region(config: Config, grid) -> xr.DataArray:
    """Return a mask for the tagging region, on the same grid as the input data."""
    region = config.tagging_region

    if isinstance(region, BoundingBox):
        lat, lon = grid["latitude"], grid["longitude"]
        in_lat = (region.south <= lat) & (lat <= region.north)
        if region.west > region.east:  # the region crosses the antimeridian
            in_lon = (region.west <= lon) | (lon <= region.east)
        else:
            in_lon = (region.west <= lon) & (lon <= region.east)
        return (in_lat & in_lon).astype(int)

    if region.suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = region_mask(region, grid)
        logger.info("Writing mask to debug folder.")
        (config.output_folder / "debug").mkdir(parents=True, exist_ok=True)
        mask.to_dataset().to_netcdf(config.output_folder / "debug/tagging_region.nc")
        return mask

    try:
        return (
            xr.open_dataarray(region)
            .sortby(["latitude", "longitude"])
            .sel(
                latitude=grid["latitude"],
                longitude=grid["longitude"],
                method="nearest",
                tolerance=0.001,
            )
        )
    except KeyError as exc:
        raise ValueError(f"{region} should have the same grid as the data") from exc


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
    if config.layer_boundaries is None:
        output = to_two_layers(output)
    path = output_path(t, config)
    config.output_folder.mkdir(parents=True, exist_ok=True)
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
