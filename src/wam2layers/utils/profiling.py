import logging
import time

import numpy as np
import psutil
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.config import Config
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import get_boundary

logger = logging.getLogger(__name__)


class Profiler:
    def __init__(self):
        self.t0 = time.time()
        self.mem0 = self._current_memory()

    def __call__(self):
        """Report memory and time increments."""
        dt = round((time.time() - self.t0), 2)
        dmem = self._current_memory() - self.mem0
        # self.t0 = time.time()
        # self.mem0 = self._current_memory()
        return dt, dmem

    def _current_memory(self):
        return psutil.Process().memory_info().rss / (1024 * 1024)


class ProgressTracker:
    def __init__(self, config: Config, grid: DatasetCoordinates, s_track: np.ndarray):
        """Keep track of tagged and tracked moisture."""
        self.config = config
        self.grid = grid
        # After a restart, there is already tagged moisture in the atmosphere. Count it as
        # tagged, because we don't know the totals of the previous run.
        self.tagged = self.total(s_track)
        self.tracked = 0
        self.lost = 0
        self.gained = 0
        self.boundary_transport = 0
        self.profile = Profiler()
        self.stability_correction_previous_grid = 0.0
        self.stability_correction_previous_factor = 1.0

    def total(self, field: np.ndarray) -> float:
        """Add up all grid cells, weighted by their area. Ignore missing values."""
        weights = np.cos(np.deg2rad(self.grid["latitude"].values))
        return np.nansum(field * weights[:, None])

    def print_progress(self, t, output: dict[str, np.ndarray], s_track: np.ndarray):
        """Log where the tagged moisture went, in percentages of all that was tagged.

        The output is what was accumulated since the previous call.
        """
        if self.config.tracking_direction == "backward":
            self.tagged += self.total(output["tagged_precip"])
            self.tracked += self.total(output["e_track"])
        else:
            self.tagged += self.total(output["tagged_evap"])
            self.tracked += self.total(output["p_track_lower"])
            self.tracked += self.total(output["p_track_upper"])

        losses = output["losses"]
        boundary = get_boundary(losses, periodic=self.config.periodic_boundary)
        self.boundary_transport += self.total(np.where(boundary, losses, 0))
        self.lost += self.total(np.where(boundary, 0, losses))
        self.gained += self.total(output["gains"])

        percent = 100 / self.tagged if self.tagged else np.nan
        in_atmosphere = self.total(s_track)
        out = self.tracked + in_atmosphere + self.boundary_transport + self.lost
        time, memory = self.profile()

        logger.info(
            f"{t} - "
            f"Tracked moisture: {self.tracked * percent:.2f}%. "
            f"Tagged in atmosphere: {in_atmosphere * percent:.2f}%. "
            f"Boundary transport: {self.boundary_transport * percent:.2f}%. "
            f"Lost moisture: {self.lost * percent:.2f}%. "
            f"Gained moisture: {self.gained * percent:.2f}%. "
            f"Tagging closure: {(out - self.gained) * percent:.2f}%. "
            f"Time since start: {time}s, RAM: {memory:.2f} MB"
        )

    def track_stability_correction(
        self, correction_factor: np.ndarray, t: CfDateTime
    ) -> None:
        """Issue warning if correction exceeds criterion.

        Warning advises to reduce the timestep.

        Criteria:
        1. A correction is applied for more than 5% of the grid (first time)
        2. At least 10% more of the grid is corrected compared to the last warning
        3. Previous strongest correction factor is exceeded by 10%
        """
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

        if warn:
            # Write correction field to output debug file
            debug_dir = self.config.output_folder / "debug"
            debug_dir.mkdir(exist_ok=True)
            timestamp = t.strftime("%Y%m%d-%H%M%S")
            filename = debug_dir / f"stability_correction_{timestamp}.nc"

            field = xr.DataArray(correction_factor, self.grid, name="correction_factor")
            field.to_netcdf(filename)

            logger.warning(
                f"Warning: stability correction applied to {corrected_percent:.1f}% of "
                "grid.\n"
                f"    Average correction factor was {field.mean():.2f}, "
                f"the strongest correction factor was {strongest_correction:.2f}\n"
                f"    The correction factor field is written to {filename}.\n"
                "    The next warning will only be raised when at least 10% more cells "
                "are corrected, or the strongest correction factor is 10% stronger."
            )
