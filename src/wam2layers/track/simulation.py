"""Run a moisture tracking experiment, in one go or step by step."""

import logging
import math
from collections import Counter

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.forcing import ForcingData
from wam2layers.model.grid import Grid
from wam2layers.model.state import State, StepForcing
from wam2layers.model.step import courant_number, step
from wam2layers.track.tagging import load_tagging_region
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.monitoring import Profiler, ProgressTracker

logger = logging.getLogger(__name__)


# Splitting a timestep in more parts costs too much time, and is a sign of a cell that
# holds little moisture with a large flux through it, e.g. in a thin, dry layer. There,
# the fluxes are reduced instead, as near the poles (see cap_outflow).
MAX_SUBSTEPS = 10


class Simulation:
    """A moisture tracking experiment, driven by forcing data.

    The simulation doesn't read or write files itself: it gets the forcing data as a
    function of time, and gives its output back. For example:

        config = Config.from_yaml("config.yaml")
        sim = Simulation(forcing.from_config(config), config)
        sim.step()  # a single timestep
        sim.output.s_track_restart.sum("layer").plot()  # look at the current state
        for time, output in sim.run():  # continue until the end
            io.write_output(output, time, config)

    The state never changes in place, so `saved = sim.time, sim.state` keeps a
    snapshot, and `sim.time, sim.state = saved` goes back to it.

    Arguments:
        forcing: the forcing data, such as forcing.from_config(config)
        config: the settings of the experiment
        tagging_region: which part of each grid cell is tagged, from 0 to 1; by
            default from the config
        s_track: the tracked moisture at the start, [L, M, N]; by default none

    Attributes:
        time: the current time; it decreases when tracking backward
        state: the tracked moisture now, and the totals since the last output
    """

    def __init__(
        self,
        forcing: ForcingData,
        config: Config,
        tagging_region: xr.DataArray | None = None,
        s_track: np.ndarray | None = None,
    ):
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
        self.forcing = forcing
        first = forcing.at(self.time)
        self.coords = first.drop_vars("layer", errors="ignore").coords
        self.grid = Grid.of(first, config.periodic_boundary)
        if s_track is None:
            s_track = 0 * first["s"].transpose("layer", ...).values
        self.state = State.start(s_track)

        if tagging_region is None:
            tagging_region = load_tagging_region(config, self.coords)
        self.tagging_region = tagging_region
        self.progress = ProgressTracker(
            self.output,
            self.profile,
            config.tracking_direction,
            config.periodic_boundary,
        )
        if abs(self.coords["latitude"]).max() > 80:
            logger.warning(
                "The domain reaches beyond 80 degrees latitude. The grid cells there "
                "are so narrow that timesteps are not split for them: where moisture "
                "would move further than one grid cell, the fluxes are reduced instead."
            )

    def run(self):
        """Continue until the end, and give the output at each output time.

        This is a generator: nothing happens until you loop over it.

        Yields:
            the time, and the output since the previous output time
        """
        while not self.finished:
            self.step()
            output_time = round_cftime(self.time, self.config.output_frequency, "floor")
            if self.time == output_time or self.finished:
                yield self.time, self.take_output()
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
        cap_outflow).
        """
        start, end = self.time, self.time + self.dt
        n = 1 if self.config.fixed_timestep else self.substeps(start, end)
        self.capped += n > MAX_SUBSTEPS
        n = min(n, MAX_SUBSTEPS)
        self.substeps_used[n] += 1
        for i in range(n):
            self.time = start + (self.dt * i / n).round("1us")
            with self.profile("reading"):
                forcing = self.forcing.during(
                    self.time, self.time + self.dt / n, self.grid
                )
            with self.profile("calculating"):
                dt, kvf = self.dt.total_seconds() / n, self.config.kvf
                tagging = self.tagging_mask(self.time + self.dt / n / 2)
                scheme = self.config.advection_scheme
                self.state = step(
                    self.state, forcing, tagging, self.grid, dt, kvf, scheme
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
                self.forcing.fields(t, self.grid, "s", "fx", "fy") for t in (start, end)
            )
        s, dt = np.minimum(s0, s1), self.dt.total_seconds()
        courant = np.maximum(
            courant_number(StepForcing(s, s, *fluxes0, 0, 0), self.grid, dt),
            courant_number(StepForcing(s, s, *fluxes1, 0, 0), self.grid, dt),
        )
        away_from_poles = abs(self.coords["latitude"].values) <= 80
        return max(1, math.ceil(courant[:, away_from_poles].max()))

    def tagging_mask(self, time):
        """Return which part of each grid cell is tagged at this time, from 0 to 1.

        A step asks for its middle, like the fluxes. With the start of the step, the
        step that begins where the tagging period ends would be tagged as well.
        """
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
        return xr.Dataset(fields, coords=self.coords)

    def take_output(self) -> xr.Dataset:
        """Return the output, report on it, and start again with new totals."""
        output = self.output
        self.progress.track_stability_correction(
            self.state.correction, output, self.config, self.time
        )
        self.progress.report(self.time, output)
        self.state = State.start(self.state.s_track)
        return output
