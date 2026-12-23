"""Writes the results of the tracker to files, and reports the progress."""

import logging
import time
from datetime import timedelta
from typing import Literal

import numpy as np
import xarray as xr

from wam2layers.bmi.component import Clock, Component, duration
from wam2layers.bmi.variables import DIAGNOSTICS, METERS, TRACKED_STATES
from wam2layers.config import Config
from wam2layers.tracking.io import write_output
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.grid import get_boundary

logger = logging.getLogger(__name__)

# name in the output file -> the meters that it is the increase of
BACKWARD = {"e_track": ["left_lower", "left_upper"], "tagged_precip": ["entered"]}
FORWARD = {
    "p_track_upper": ["left_upper"],
    "p_track_lower": ["left_lower"],
    "tagged_evap": ["entered"],
}
BOTH = {"losses": ["losses"], "gains": ["gains"]}


class Output(Component):
    """Writes a file at every multiple of `output_frequency`, and at the end.

    The time step is the time until the next file, so it can vary.
    """

    name = "WAM2layers output"
    inputs = {**TRACKED_STATES, **METERS, **DIAGNOSTICS}

    def setup(self, x, y, experiment):
        self.allocate(x, y)
        config = self.experiment = Config(**experiment)
        dates = experiment["tracking_start_date"], experiment["tracking_end_date"]
        self.forward = config.tracking_direction == "forward"
        self.clock = Clock.from_settings(
            *dates, config.tracking_direction, config.calendar
        )
        self.end_time = duration(*dates, config.calendar, config.timestep)
        self.fields = {**(FORWARD if self.forward else BACKWARD), **BOTH}
        self.previous = {key: self.values[key].copy() for key in METERS}
        self.started = time.time()

    def get_time_step(self) -> float:
        """Return the time until the next file."""
        now = self.clock.date(self.time)
        how: Literal["ceil", "floor"] = "ceil" if self.forward else "floor"
        due = round_cftime(now, self.experiment.output_frequency, how)
        if due == now:  # we are at an output time, so take the next one
            a_bit_later = now + self.clock.sign * timedelta(seconds=1)
            due = round_cftime(a_bit_later, self.experiment.output_frequency, how)
        seconds = abs((due - now).total_seconds())
        return float(min(seconds, self.end_time - self.time))

    def step(self):
        previous, now = self.time, self.time + self.get_time_step()
        increase = {key: self.values[key] - self.previous[key] for key in METERS}
        self.previous = {key: self.values[key].copy() for key in METERS}

        fields = {
            "s_track_upper_restart": self.values["s_track_upper"],
            "s_track_lower_restart": self.values["s_track_lower"],
        }
        for name, meters in self.fields.items():
            fields[name] = sum(increase[key] for key in meters)

        dims = ("latitude", "longitude")
        coords = {"latitude": self.y, "longitude": self.x}
        ds = xr.Dataset({k: (dims, v) for k, v in fields.items()}, coords=coords)
        date = self.clock.date(now)
        self.report(date)
        write_output(ds, self.clock.date(previous), date, self.experiment)

    def report(self, date):
        """Say where the tagged water is, as a percentage of all water that was tagged."""
        weight = np.cos(np.deg2rad(self.y))[:, None]
        total = {key: (v * weight).sum() for key, v in self.values.items()}
        edge = get_boundary(self.values["losses"], self.experiment.periodic_boundary)
        over_edge = (self.values["losses"] * weight)[edge].sum()

        parts = {
            "Tracked moisture": total["left_lower"] + total["left_upper"],
            "Tagged in atmosphere": total["s_track_lower"] + total["s_track_upper"],
            "Boundary transport": over_edge,
            "Lost moisture": total["losses"] - over_edge,
            "Gained moisture": total["gains"],
        }
        accounted_for = sum(parts.values()) - 2 * total["gains"]  # gains come on top
        parts["Tagging closure"] = accounted_for
        entered = total["entered"] or np.nan
        percentages = [f"{k}: {v / entered:.2%}." for k, v in parts.items()]
        logger.info(
            f"{date} - {' '.join(percentages)} "
            f"Time since start: {time.time() - self.started:.1f}s"
        )
        if self.values["limited_fraction"][0] > 0.05:
            logger.info(
                f"    In the last time step, fluxes were reduced in "
                f"{self.values['limited_fraction'][0]:.0%} of the grid cells, by up to "
                f"a factor {self.values['strongest_limit'][0]:.2f}, to keep the "
                "calculation stable. If this is much, consider a shorter time step."
            )
