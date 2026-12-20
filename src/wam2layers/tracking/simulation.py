"""Run a moisture tracking experiment, in one go or step by step."""

import logging

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.tracking.core import calculate_fz, stabilize_fluxes, step
from wam2layers.tracking.io import (
    load_data,
    load_tagging_region,
    output_path,
    write_output,
)
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.grid import get_grid_info, stagger_x, stagger_y
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)

LAYERS = ["lower", "upper"]


def stack(ds, name):
    """Combine the lower and upper layer into one array."""
    return np.array([ds[f"{name}_{layer}"] for layer in LAYERS])


class Simulation:
    """A moisture tracking experiment.

    For example:

        sim = Simulation(Config.from_yaml("config.yaml"))
        sim.step()  # a single timestep
        sim.output.s_track_lower_restart.plot()  # look at the current state
        sim.run()  # continue until the end

    Attributes:
        config: the settings of the experiment
        time: the current time; it decreases when tracking backward
        output: the tracked moisture that is in the atmosphere now, and the totals since
            the last time that output was written to file
    """

    def __init__(self, config: Config):
        self.config = config
        self.backward = config.tracking_direction == "backward"
        if self.backward:
            self.time, self.end = config.tracking_end_date, config.tracking_start_date
            self.totals = ["e_track", "tagged_precip", "losses", "gains"]
        else:
            self.time, self.end = config.tracking_start_date, config.tracking_end_date
            self.totals = ["p_track_upper", "p_track_lower", "tagged_evap"]
            self.totals += ["losses", "gains"]

        # Start with empty fields, or with the tracked moisture at the end of a previous run
        grid = load_data(self.time, config, "states").coords
        fields = ["s_track_upper_restart", "s_track_lower_restart", *self.totals]
        empty = xr.DataArray(0, coords=grid).astype("float32")
        self.output = xr.Dataset({name: empty.copy() for name in fields})
        if config.restart:
            previous = xr.open_dataset(output_path(self.time, config)).isel(time=0)
            for name in fields[:2]:
                self.output[name].values = previous[name].values

        self.tagging_region = load_tagging_region(config, grid)
        self.progress = ProgressTracker(
            self.output, config.tracking_direction, config.periodic_boundary
        )
        logger.info(f"Output will be written to {config.output_folder.absolute()}.")

    def run(self):
        """Continue until the end of the experiment, and write output along the way."""
        while not self.finished:
            self.step()
            output_time = round_cftime(self.time, self.config.output_frequency, "floor")
            if self.time == output_time or self.finished:
                self.write()
        logger.info("Experiment complete.")

    @property
    def finished(self):
        """Whether the next step would go past the end of the experiment."""
        dt = pd.Timedelta(seconds=self.config.timestep)
        if self.backward:
            return self.time - dt < self.end
        return self.time + dt > self.end

    def step(self):
        """Move one timestep forward, or backward when tracking backward."""
        config = self.config
        timestep, periodic = config.timestep, config.periodic_boundary
        dt = pd.Timedelta(seconds=timestep) * (-1 if self.backward else 1)

        # Load the total moisture before and after this step, and the fluxes in between
        start, end = self.time, self.time + dt
        s_start = stack(load_data(start, config, "states"), "s")
        s_end = stack(load_data(end, config, "states"), "s")
        fluxes = load_data(start + dt / 2, config, "fluxes")
        precip, evap = fluxes.precip.values, fluxes.evap.values

        # Convert horizontal fluxes to kg/s through each side of a grid cell
        area, dy, dx = get_grid_info(fluxes)
        area = area[:, np.newaxis]
        fx, fy, correction = stabilize_fluxes(
            stack(fluxes, "fx") * dy, stack(fluxes, "fy") * dx, s_start, area, timestep
        )
        self.progress.track_stability_correction(correction, self.output, config, start)

        # The vertical flux follows from the change in time, always looking forward
        s0, s1 = (s_end, s_start) if self.backward else (s_start, s_end)
        fz = calculate_fz(
            fx, fy, s0, s1, precip, evap, area, timestep, config.kvf, periodic
        )
        fx = np.array([stagger_x(f, periodic) for f in fx])
        fy = np.array([stagger_y(f, periodic) for f in fy])

        # Rain comes from both layers, and all moisture evaporates into the lower layer
        precip = precip * s_start / s_start.sum(axis=0)
        evap = np.array([evap, 0 * evap])

        # Backward in time, all fluxes change sign, and rain and evaporation trade places
        source, sink = (precip, evap) if self.backward else (evap, precip)
        if self.backward:
            fx, fy, fz = -fx, -fy, -fz

        output = self.output
        tagged = self.tagging_mask(start) * source
        s_track, tracked, losses, gains = step(
            np.array([output[f"s_track_{layer}_restart"] for layer in LAYERS]),
            s_start,
            s_end,
            fx,
            fy,
            fz,
            tagged,
            sink,
            area,
            timestep,
            config.kvf,
            periodic,
        )

        output["s_track_lower_restart"].values = s_track[0]
        output["s_track_upper_restart"].values = s_track[1]
        output["losses"] += losses
        output["gains"] += gains
        if self.backward:
            output["tagged_precip"] += tagged.sum(axis=0) * timestep
            output["e_track"] += tracked[0]
        else:
            output["tagged_evap"] += tagged.sum(axis=0) * timestep
            output["p_track_lower"] += tracked[0]
            output["p_track_upper"] += tracked[1]
        self.time = end

    def tagging_mask(self, time):
        """Return which part of each grid cell is tagged at this time, from 0 to 1."""
        if not self.config.tagging_start_date <= time <= self.config.tagging_end_date:
            return 0
        if "time" in self.tagging_region.dims:
            return self.tagging_region.sel(time=time, method="nearest").values
        return self.tagging_region.values

    def write(self):
        """Write the output to a file, and start again with new totals."""
        self.progress.print_progress(self.time, self.output)
        self.progress.store_intermediate_states(self.output)
        write_output(self.output, self.time, self.config)
        self.output[self.totals] *= 0
