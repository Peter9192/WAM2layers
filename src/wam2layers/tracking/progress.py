"""Tell how a run is doing."""

import logging
import time

import numpy as np
import psutil
import xarray as xr

from wam2layers.config import Config

logger = logging.getLogger(__name__)


class Progress:
    """Keep account of all tagged water since the start of the run."""

    def __init__(self, config: Config):
        self.start = time.time()
        self.memory = self._memory()
        self.totals = dict.fromkeys(["entered", "left", "escaped", "lost", "gained"], 0.0)

    def __call__(self, t, tracked: np.ndarray, output: dict[str, np.ndarray]) -> None:
        for name in self.totals:
            self.totals[name] += np.sum(output[name])
        tagged = self.totals["entered"]
        percent = {
            name: 100 * amount / tagged if tagged else np.nan
            for name, amount in {**self.totals, "still": tracked.sum()}.items()
        }
        closure = (
            percent["left"]
            + percent["still"]
            + percent["escaped"]
            + percent["lost"]
            - percent["gained"]
        )
        logger.info(
            f"{t} - "
            f"Tracked moisture: {percent['left']:.2f}%. "
            f"Tagged in atmosphere: {percent['still']:.2f}%. "
            f"Boundary transport: {percent['escaped']:.2f}%. "
            f"Lost moisture: {percent['lost']:.2f}%. "
            f"Gained moisture: {percent['gained']:.2f}%. "
            f"Tagging closure: {closure:.2f}%. "
            f"Time since start: {time.time() - self.start:.2f}s, "
            f"RAM: {self._memory() - self.memory:.2f} MB"
        )

    def _memory(self) -> float:
        return psutil.Process().memory_info().rss / 1024**2


class StabilityWarnings:
    """Warn if the horizontal fluxes have to be reduced to keep the model stable.

    Only warns if it is worse than the last time: when the strongest correction is at least 10%
    stronger, or when more than 5% of the grid is corrected and at least 10% more than before.
    """

    def __init__(self, config: Config, grid):
        self.config = config
        self.grid = grid
        self.strongest = 1.0
        self.part = 0.0

    def __call__(self, correction: np.ndarray, t) -> None:
        """Check the correction factors of one time step: (layer, latitude, longitude)."""
        strongest = correction.min()
        part = 100 * np.mean(correction < 1)
        if strongest < self.strongest / 1.1:
            self.strongest = strongest
        elif part > 5 and part > self.part * 1.1:
            self.part = part
        else:
            return

        debug_dir = self.config.output_folder / "debug"
        debug_dir.mkdir(exist_ok=True)
        filename = debug_dir / f"stability_correction_{t.strftime('%Y%m%d-%H%M%S')}.nc"
        xr.DataArray(
            correction,
            coords={"layer": ["upper", "lower"], **self.grid},
            dims=("layer", "latitude", "longitude"),
            name="correction_factor",
        ).to_netcdf(filename)
        logger.warning(
            f"Warning: stability correction applied to {part:.1f}% of grid.\n"
            f"    Average correction factor was {correction.mean():.2f}, "
            f"the strongest correction factor was {strongest:.2f}\n"
            f"    The correction factor field is written to {filename}.\n"
            "    The next warning will only be raised when at least 10% more cells "
            "are corrected, or the strongest correction factor is 10% stronger."
        )
