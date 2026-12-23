"""Made-up weather, for the demo and the tests: a globe, or any grid, without downloads.

It isn't realistic, but it has what makes the calculation hard: jet streams across the
dateline, fast wind around the poles, places without any wind, dew, storms with more rain
than there is water, and dry air above, so that the vertical flux hits its limit.
`tests/test_scale.py` checks that all limits are reached.
"""

import numpy as np

from wam2layers.scale import clock


class Example:
    calendar = "360_day"
    boundary = 0.72878581, 7438.803223

    def __init__(self, ny=46, nx=72, hours=6, days=60, seed=1):
        """hours: time between two inputs"""
        self.step = hours * 3600
        start = clock.seconds("2001-02-25", self.calendar)  # has a 30 February
        self.times = start + self.step * np.arange(days * 24 // hours + 1)
        self.lat = np.linspace(90, -90, ny)
        self.lon = -180 + 360 / nx * np.arange(nx)
        self.p = np.array([10.0, 100, 250, 500, 700, 850, 925, 1000]) * 100
        self.random = np.random.default_rng(seed).random(8) * 2 * np.pi

    def read(self, index):
        day = index * self.step / 86400
        a = self.random
        y, x = np.radians(self.lat)[:, None], np.radians(self.lon)[None, :]
        wave = np.sin(3 * x - 0.9 * day + a[0]) * np.cos(y) ** 2
        wave2 = np.sin(5 * x + 0.5 * day + 2 * y + a[1]) * np.cos(y) ** 2
        height = (1 - self.p / 1e5)[:, None, None]  # 0 at the surface, 1 at the top
        jet = 25 * np.sin(2 * np.abs(y)) ** 2 - 6 * np.cos(y) ** 8
        u = (0.4 + 1.5 * height) * jet * (1 + 0.3 * wave2) + 5 * wave
        v = (0.5 + height) * 12 * wave + 3 * height * np.cos(x + a[2])
        # A vortex around both poles, that crosses more than half a cell in a time step
        u = u + 80 * np.exp(-(((np.abs(y) - 1.45) / 0.1) ** 2)) * np.ones_like(x)
        still = (np.abs(y) < 0.2) & (np.abs(x) < 0.5)  # exactly no wind
        u, v = np.where(still, 0, u), np.where(still, 0, v)
        warm = np.cos(y) ** 2
        humid = (0.001 + 0.016 * warm) * (1 + 0.4 * wave2)
        q = humid * np.exp(-4 * height) * np.ones_like(u)
        # Very dry above, at some places: there the vertical flux soon is at its limit
        q = np.where((height > 0.2) & (wave > 0.7), q * 0.01, q)
        mountains = 30000 * np.exp(-((y - 0.6) ** 2 + (x - 1.5) ** 2) * 8)
        ps = 101000 - mountains + 1500 * wave
        rain = np.maximum(0, wave2 - 0.5) * warm * 4e-4

        # Two storms with more rain than there is water, one of them at the dateline: soon
        # all water in the cell is tracked, and the model has to throw some away. And a
        # lake with too much evaporation, which does the same for forward tracking.
        def spot(lat, lon):
            east = 2 * np.sin((x - np.radians(lon)) / 2)
            return np.exp(-30 * ((y - np.radians(lat)) ** 2 + east**2))

        rain = rain + 2e-3 * (spot(11, 175) + spot(11, 40)) * (np.sin(day * 6) > 0)
        lake = 2e-3 * spot(-30, -178)
        evaporation = 5e-5 * warm * (1 + np.sin(2 * np.pi * day + x)) + lake - 2e-6
        from wam2layers.scale.sources import rain_and_evaporation

        rain, evaporation = rain_and_evaporation(rain, evaporation)
        return {
            "q": q, "u": u, "v": v, "p": self.p, "ps": ps, "qs": humid,
            "us": u[-1] * 0.8, "vs": v[-1] * 0.8, "precip": rain, "evap": evaporation,
        }  # fmt: skip
