"""The forcing data, interpolated linearly to any time, as the model steps need it."""

import numpy as np
import xarray as xr

from wam2layers.config import Config
from wam2layers.conventions.checks import check_input
from wam2layers.conventions.layers import AT_SIDES
from wam2layers.forcing.store import ForcingData
from wam2layers.model.grid import Grid, face_fluxes, get_grid_info
from wam2layers.model.state import Forcing
from wam2layers.utils.calendar import CfDateTime, round_cftime

LAYERED, SURFACE = ["s", "fx", "fy"], ["precip", "evap"]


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
