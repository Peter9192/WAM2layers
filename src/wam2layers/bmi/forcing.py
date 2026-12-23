"""Plays the atmosphere, forward or in reverse, for the tracker to run on."""

from functools import lru_cache

import numpy as np

from wam2layers.bmi.component import Clock, Component, duration
from wam2layers.bmi.variables import FLUXES, STATES
from wam2layers.tracking.io import input_path, open_preprocessed
from wam2layers.utils.calendar import round_cftime

# short name in the preprocessed files -> short name in this component
STATE_NAMES = {"s_upper": "s_upper_end", "s_lower": "s_lower_end"}


class Forcing(Component):
    """Interpolates preprocessed data to the time steps of the tracker.

    After each update there are the states at the start and the end of that time step,
    and the fluxes halfway. With `direction: backward` the tape is played in reverse.
    """

    name = "WAM2layers forcing"
    outputs = {**STATES, **FLUXES}

    def setup(
        self, folder, direction, start_date, end_date, calendar, timestep,
        input_frequency, domain=None,
    ):  # fmt: skip
        self.input_frequency = input_frequency
        self.timestep = timestep
        self.end_time = duration(start_date, end_date, calendar, timestep)
        self.clock = Clock.from_settings(start_date, end_date, direction, calendar)

        # A step touches at most three hours; every hour is used in several steps
        self.read = lru_cache(maxsize=3)(self._read)
        self.open = lru_cache(maxsize=2)(
            lambda day: open_preprocessed(input_path(day, folder), domain)
        )
        grid = self.open_day(self.clock.start)
        self.allocate(grid.longitude, grid.latitude)
        self._load_states(self.clock.start)

    def step(self):
        v = self.values
        v["s_upper_start"][:] = v["s_upper_end"]
        v["s_lower_start"][:] = v["s_lower_end"]
        self._load_states(self.clock.date(self.time + self.timestep))

        fluxes = self.interpolate(self.clock.date(self.time + self.timestep / 2))
        for name in FLUXES:
            fluxes(name, out=v[name])

    def _load_states(self, date):
        states = self.interpolate(date)
        for name, key in STATE_NAMES.items():
            states(name, out=self.values[key])

    def interpolate(self, date):
        """Return a function that gives a variable, interpolated linearly to date."""
        before = round_cftime(date, self.input_frequency, "floor")
        if date == before:
            data = self.read(before)
            return lambda name, out: np.copyto(out, data[name])

        after = round_cftime(date, self.input_frequency, "ceil")
        weight = (date - before) / (after - before)
        data0, data1 = self.read(before), self.read(after)

        def interpolated(name, out):
            np.subtract(data1[name], data0[name], out=out)
            out *= weight
            out += data0[name]

        return interpolated

    def open_day(self, date):
        return self.open(date.replace(hour=0, minute=0, second=0, microsecond=0))

    def _read(self, date) -> dict[str, np.ndarray]:
        ds = self.open_day(date)[[*STATE_NAMES, *FLUXES]].sel(time=date)
        return {name: da.values for name, da in ds.items()}
