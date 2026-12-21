"""Run a moisture tracking experiment, in one go or step by step."""

import logging
import math
from collections import Counter

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.tracking.core import Forcing, State, courant_number, step
from wam2layers.tracking.io import (
    InputData,
    load_tagging_region,
    output_path,
    write_output,
)
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.layers import from_two_layers
from wam2layers.utils.profiling import Profiler, ProgressTracker

logger = logging.getLogger(__name__)

# Splitting a timestep in more parts costs too much time, and is a sign of a cell that
# holds little moisture with a large flux through it, e.g. in a thin, dry layer. There,
# the fluxes are reduced instead, as near the poles (see limit_fluxes).
MAX_SUBSTEPS = 10


class Simulation:
    """A moisture tracking experiment.

    For example:

        sim = Simulation(Config.from_yaml("config.yaml"))
        sim.step()  # a single timestep
        sim.output.s_track_restart.sum("layer").plot()  # look at the current state
        sim.run()  # continue until the end

    Attributes:
        config: the settings of the experiment
        time: the current time; it decreases when tracking backward
        state: the tracked moisture now, and the totals since the last output
    """

    def __init__(self, config: Config):
        self.config = config
        self.backward = config.tracking_direction == "backward"
        if self.backward:
            self.time, self.end = config.tracking_end_date, config.tracking_start_date
        else:
            self.time, self.end = config.tracking_start_date, config.tracking_end_date
        self.profile = Profiler()
        self.substeps_used = Counter()
        self.capped = 0  # steps that needed more than MAX_SUBSTEPS
        self.dt = pd.Timedelta(seconds=config.timestep) * (-1 if self.backward else 1)
        self.data = InputData(config)

        # Start without tracked moisture, or with what was left at the end of a
        # previous run
        [s_track] = self.data.at(self.time, "s")
        s_track = 0 * s_track
        if config.restart:
            previous = xr.open_dataset(output_path(self.time, config)).isel(time=0)
            previous = from_two_layers(previous)
            s_track = previous.s_track_restart.transpose("layer", ...).values
        self.state = State.start(s_track)

        self.tagging_region = load_tagging_region(config, self.data.coords)
        self.progress = ProgressTracker(
            self.output,
            self.profile,
            config.tracking_direction,
            config.periodic_boundary,
        )
        if abs(self.data.coords["latitude"]).max() > 80:
            logger.warning(
                "The domain reaches beyond 80 degrees latitude. The grid cells there "
                "are so narrow that timesteps are not split for them: where moisture "
                "would move further than one grid cell, the fluxes are reduced instead."
            )
        logger.info(f"Output will be written to {config.output_folder.absolute()}.")

    def run(self):
        """Continue until the end of the experiment, and write output along the way."""
        while not self.finished:
            self.step()
            output_time = round_cftime(self.time, self.config.output_frequency, "floor")
            if self.time == output_time or self.finished:
                self.write()
        if split := {n: count for n, count in self.substeps_used.items() if n > 1}:
            parts = ", ".join(f"{count} in {n}" for n, count in sorted(split.items()))
            logger.info(f"Timesteps were split because of strong wind: {parts}.")
        if self.capped:
            logger.warning(
                f"{self.capped} timesteps needed more than {MAX_SUBSTEPS} parts. They "
                f"were split in {MAX_SUBSTEPS}, and the fluxes were reduced where "
                "moisture would still move further than one grid cell."
            )
        logger.info(f"Experiment complete. {self.profile.summary()}")

    @property
    def finished(self):
        """Whether the next step would go past the end of the experiment."""
        if self.backward:
            return self.time + self.dt < self.end
        return self.time + self.dt > self.end

    def step(self):
        """Move one timestep forward, or backward when tracking backward.

        Where the wind is so strong that moisture would move further than one grid
        cell, the timestep is split into smaller steps, unless the timestep is fixed.
        Near the poles, the grid cells are so narrow that this would take too many
        steps; there, and beyond MAX_SUBSTEPS, the fluxes are reduced instead (see
        limit_fluxes).
        """
        start, end = self.time, self.time + self.dt
        n = 1 if self.config.fixed_timestep else self.substeps(start, end)
        self.capped += n > MAX_SUBSTEPS
        n = min(n, MAX_SUBSTEPS)
        self.substeps_used[n] += 1
        for i in range(n):
            self.time = start + (self.dt * i / n).round("1us")
            with self.profile("reading"):
                forcing = self.data.forcing(self.time, self.time + self.dt / n)
            with self.profile("calculating"):
                dt, kvf = self.dt.total_seconds() / n, self.config.kvf
                tagging = self.tagging_mask(self.time)
                scheme = self.config.advection_scheme
                self.state = step(
                    self.state, forcing, tagging, self.data.grid, dt, kvf, scheme
                )
        self.time = end

    def substeps(self, start, end) -> int:
        """Return in how many steps the moisture moves at most one grid cell.

        Between two input times, the fluxes and the moisture change linearly. So the
        outflow of a cell is largest at the start or the end of the step, and the
        moisture is smallest at one of those times.
        """
        with self.profile("reading"):
            (s0, *fluxes0), (s1, *fluxes1) = (
                self.data.at(t, "s", "fx", "fy") for t in (start, end)
            )
        s, dt = np.minimum(s0, s1), self.dt.total_seconds()
        courant = np.maximum(
            courant_number(Forcing(s, s, *fluxes0, 0, 0), self.data.grid, dt),
            courant_number(Forcing(s, s, *fluxes1, 0, 0), self.data.grid, dt),
        )
        away_from_poles = abs(self.data.coords["latitude"].values) <= 80
        return max(1, math.ceil(courant[:, away_from_poles].max()))

    def tagging_mask(self, time):
        """Return which part of each grid cell is tagged at this time, from 0 to 1."""
        if not self.config.tagging_start_date <= time <= self.config.tagging_end_date:
            return 0
        if "time" in self.tagging_region.dims:
            return self.tagging_region.sel(time=time, method="nearest").values
        return self.tagging_region.values

    @property
    def output(self) -> xr.Dataset:
        """The state, with the names and coordinates of the output files."""
        s_track, tracked, tagged, losses, gains, _ = self.state
        dims = ("latitude", "longitude")
        layers = ("layer", *dims)
        fields = {"s_track_restart": (layers, s_track)}
        if self.backward:
            fields |= {"e_track": (dims, tracked[0]), "tagged_precip": (dims, tagged)}
        else:
            fields |= {"p_track": (layers, tracked), "tagged_evap": (dims, tagged)}
        fields |= {"losses": (dims, losses), "gains": (dims, gains)}
        return xr.Dataset(fields, coords=self.data.coords)

    def write(self):
        """Write the output to a file, and start again with new totals."""
        output = self.output
        self.progress.track_stability_correction(
            self.state.correction, output, self.config, self.time
        )
        self.progress.report(self.time, output)
        with self.profile("writing"):
            write_output(output, self.time, self.config)
        self.state = State.start(self.state.s_track)
