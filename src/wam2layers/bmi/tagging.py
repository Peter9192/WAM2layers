"""Says which part of the water that enters the atmosphere is tagged."""

from pathlib import Path

import xarray as xr

from wam2layers.bmi.component import Clock, Component, duration
from wam2layers.bmi.variables import TAG
from wam2layers.tracking.io import load_tagging_region
from wam2layers.utils.calendar import cftime_from_iso


class Tagging(Component):
    """Gives the tagging region during the tagging period, and zeros outside it."""

    name = "WAM2layers tagging"
    outputs = TAG

    def setup(
        self, x, y, region, tagging_start_date, tagging_end_date, output_folder,
        direction, start_date, end_date, calendar, timestep,
    ):  # fmt: skip
        self.allocate(x, y)
        self.timestep = timestep
        self.end_time = duration(start_date, end_date, calendar, timestep)
        self.clock = Clock.from_settings(start_date, end_date, direction, calendar)
        self.first = cftime_from_iso(tagging_start_date, calendar)
        self.last = cftime_from_iso(tagging_end_date, calendar)

        region = Path(region) if isinstance(region, str) else region
        grid = xr.Dataset(coords={"latitude": self.y, "longitude": self.x})
        self.region = load_tagging_region(region, grid, Path(output_folder)).load()

    def step(self):
        date = self.clock.date(self.time)  # start of the step
        if not self.first <= date <= self.last:
            self.values["tag"][:] = 0
        elif "time" in self.region.dims:
            self.values["tag"][:] = self.region.sel(time=date, method="nearest")
        else:
            self.values["tag"][:] = self.region
