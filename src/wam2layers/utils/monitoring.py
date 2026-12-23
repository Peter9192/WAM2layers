"""How a run is going: time and memory per part (Profiler), and the totals (ProgressTracker)."""

import logging
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import psutil

try:
    import resource
except ImportError:  # Windows
    resource = None
import xarray as xr

from wam2layers.config import Config
from wam2layers.model.grid import get_boundary

logger = logging.getLogger(__name__)


def peak_memory() -> float:
    """Return the most memory that this process has used so far, in MB."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 1e6
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes or kB


class Profiler:
    """Measure how much time and memory each part of a run takes.

    For example:

        profile = Profiler()
        with profile("reading"):
            ...
        logger.info(profile.summary())
    """

    def __init__(self):
        self.start = time.perf_counter()
        self.memory_at_start = peak_memory()
        self.seconds = defaultdict(float)
        self.memory = defaultdict(float)  # how much the peak grew during each part

    @contextmanager
    def __call__(self, part: str):
        start, memory = time.perf_counter(), peak_memory()
        yield
        self.seconds[part] += time.perf_counter() - start
        self.memory[part] += peak_memory() - memory

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def summary(self) -> str:
        other = self.elapsed - sum(self.seconds.values())
        times = [f"{part} {s:.1f} s" for part, s in self.seconds.items()]
        growth = [f"{part} +{mb:.0f} MB" for part, mb in self.memory.items() if mb]
        return (
            f"Time: {', '.join(times)}, other {other:.1f} s. "
            f"Peak memory: {peak_memory():.0f} MB "
            f"(at the start {self.memory_at_start:.0f} MB; {', '.join(growth) or '-'})."
        )


class ProgressTracker:
    def __init__(self, output, profile, direction="backward", periodic_x=False):
        """Keep track of tagged and tracked moisture."""
        self.tagged, self.tracked = {
            "backward": (["tagged_precip"], ["e_track"]),
            "forward": (["tagged_evap"], ["p_track"]),
        }[direction]
        self.periodic_x = periodic_x
        self.totals = {"tagged": self.in_atmosphere(output)}  # 0, unless we restart
        self.totals |= dict.fromkeys(["tracked", "boundary", "lost", "gained"], 0)
        self.profile = profile
        self.stability_correction_previous_grid = 0.0
        self.stability_correction_previous_factor = 1.0

    def total(self, field):
        """Sum over the grid, taking into account the size of the grid cells."""
        return (field * np.cos(np.deg2rad(field.latitude))).sum().item()

    def in_atmosphere(self, output):
        return self.total(output.s_track_restart)

    def report(self, t, output):
        """Add the output since the previous report to the totals, and print them."""
        boundary = get_boundary(output.losses, periodic=self.periodic_x)
        totals = self.totals
        totals["tagged"] += sum(self.total(output[name]) for name in self.tagged)
        totals["tracked"] += sum(self.total(output[name]) for name in self.tracked)
        totals["boundary"] += self.total(output.losses.where(boundary, 0))
        totals["lost"] += self.total(output.losses.where(~boundary, 0))
        totals["gained"] += self.total(output.gains)

        # As percentage of the moisture that was tagged so far. After a restart, this
        # includes the tagged moisture that was still in the atmosphere at that time.
        percentage = {
            name: 100 * total / totals["tagged"] if totals["tagged"] else 0
            for name, total in (
                totals | {"in_atmosphere": self.in_atmosphere(output)}
            ).items()
        }
        closure = (
            percentage["tracked"]
            + percentage["in_atmosphere"]
            + percentage["boundary"]
            + percentage["lost"]
            - percentage["gained"]
        )

        logger.info(
            f"{t} - "
            f"Tracked moisture: {percentage['tracked']:.2f}%. "
            f"Tagged in atmosphere: {percentage['in_atmosphere']:.2f}%. "
            f"Boundary transport: {percentage['boundary']:.2f}%. "
            f"Lost moisture: {percentage['lost']:.2f}%. "
            f"Gained moisture: {percentage['gained']:.2f}%. "
            f"Tagging closure: {closure:.2f}%. "
            f"Time since start: {self.profile.elapsed:.0f} s."
        )

    def track_stability_correction(
        self, correction_factor, output: xr.Dataset, config: Config, t
    ) -> None:
        """Issue warning if correction exceeds criterion.

        Warning advises to reduce the timestep.

        Criteria:
        1. A correction is applied for more than 5% of the grid (first time)
        2. At least 10% more of the grid is corrected compared to the last warning
        3. Previous strongest correction factor is exceeded by 10%
        """
        correction_factor = correction_factor.min(axis=0)  # of all layers
        corrected_percent = (correction_factor < 1).mean() * 100
        strongest_correction = correction_factor.min()

        warn = False
        if strongest_correction < self.stability_correction_previous_factor / 1.1:
            self.stability_correction_previous_factor = strongest_correction
            warn = True

        elif (
            corrected_percent > 5  # at least 5 percent of the grid should be corrected
            and corrected_percent > self.stability_correction_previous_grid * 1.1
        ):
            self.stability_correction_previous_grid = corrected_percent
            warn = True

        if config.fixed_timestep:
            advice = (
                "    The fluxes were reduced where the moisture would move further "
                "than one grid cell\n    in one timestep. Use a shorter timestep, or "
                "leave out fixed_timestep."
            )
        else:
            advice = (
                "    The fluxes were reduced where even a split timestep would move "
                "moisture\n    further than one grid cell, near the poles."
            )

        if warn:
            # Write correction field to output debug file
            # TODO: doesn't feel like the right place to do this.
            # a model object could improve the code structure.
            debug_dir = config.output_data / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            timestamp = t.strftime("%Y%m%d-%H%M%S")
            filename = debug_dir / f"stability_correction_{timestamp}.nc"

            field = xr.DataArray(
                correction_factor,
                coords=output.losses.coords,
                name="correction_factor",
            )
            field.to_netcdf(filename)

            logger.warning(
                f"Warning: stability correction applied to {corrected_percent:.1f}% of "
                "grid.\n"
                f"    Average correction factor was {correction_factor.mean():.2f}, "
                f"the strongest correction factor was {strongest_correction:.2f}\n"
                f"{advice}\n"
                f"    The correction factor field is written to {filename}.\n"
                "    The next warning will only be raised when at least 10% more cells "
                "are corrected, or the strongest correction factor is 10% stronger."
            )


@lru_cache(10)
def log_once(logger, msg: str):
    """Keep track of 10 different messages and then warn again.

    Adapted from: https://stackoverflow.com/a/66062313"""
    logger.info(msg)
