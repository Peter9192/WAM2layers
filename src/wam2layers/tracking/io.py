import datetime as pydt
import logging

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.checks import check_input
from wam2layers.config import BoundingBox, Config
from wam2layers.forcing.store import ForcingData
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.tracking.core import Forcing, Grid, face_fluxes
from wam2layers.utils.calendar import CfDateTime, round_cftime
from wam2layers.utils.grid import add_bounds, get_grid_info
from wam2layers.utils.layers import (
    AT_SIDES,
    from_two_layers,
    to_two_layers,
)
from wam2layers.utils.regions import region_mask

logger = logging.getLogger(__name__)

LAYERED, SURFACE = ["s", "fx", "fy"], ["precip", "evap"]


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


class Interpolation:
    """The forcing data, interpolated linearly to any time.

    Only the last three input times that were used are kept in memory.
    """

    def __init__(self, forcing_data: ForcingData, t: CfDateTime, config: Config):
        self.forcing_data, self.config = forcing_data, config
        self.times, self.interpolated = {}, {}
        t = round_cftime(t, config.raw_data.input_frequency, "floor")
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
        t0 = round_cftime(t, self.config.raw_data.input_frequency, "floor")
        t1 = round_cftime(t, self.config.raw_data.input_frequency, "ceil")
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
        (config.output_data / "debug").mkdir(parents=True, exist_ok=True)
        mask.to_dataset().to_netcdf(config.output_data / "debug/tagging_region.nc")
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
