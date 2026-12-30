import logging
import time
from pathlib import Path

import numpy as np
import psutil
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.utils.calendar import CfDateTime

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
    def __init__(self, tag: np.ndarray, grid: DatasetCoordinates, output_dir: Path):
        """Keep track of tagged and tracked moisture, in kg."""
        self.grid = grid
        self.output_dir = output_dir
        # After a restart, there is already tagged moisture in the atmosphere. Count it as
        # tagged, because we don't know the totals of the previous run.
        self.tagged = np.nansum(tag)
        self.tracked = 0
        self.lost = 0
        self.gained = 0
        self.boundary_transport = 0
        self.profile = Profiler()
        self.stability_correction_previous_grid = 0.0
        self.stability_correction_previous_factor = 1.0

    def print_progress(self, t, totals: dict[str, np.ndarray], tag: np.ndarray):
        """Log where the tagged moisture went, in percentages of all that was tagged.

        The totals are what was accumulated since the previous call, in kg per grid cell.
        """
        self.tagged += np.nansum(totals["tagged"])
        self.tracked += np.nansum(totals["found"])
        self.boundary_transport += np.nansum(totals["left"])
        self.lost += np.nansum(totals["lost"])
        self.gained += np.nansum(totals["gained"])

        percent = 100 / self.tagged if self.tagged else np.nan
        in_atmosphere = np.nansum(tag)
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

    def check_wind_limit(self, factor: np.ndarray, t: CfDateTime) -> None:
        """Warn if we limit the wind too much in one of the layers."""
        for factor_in_layer in factor[::-1]:
            self.track_stability_correction(factor_in_layer, t)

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
            debug_dir = self.output_dir / "debug"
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
