"""Throwaway: read stored forcing, make ledgers, follow tags."""

import math

import numpy as np
import xarray as xr
from ledger import MOVES, Air, arrive, divide, make_ledger, make_shares


class Weather:
    """Stored two-layer forcing, in kg per cell, linear between input times."""

    def __init__(self, files):
        ds = xr.open_mfdataset(files, combine="by_coords") if not isinstance(files, xr.Dataset) else files
        self.ds, lat, lon = ds, ds.latitude.values.astype(float), ds.longitude.values
        dy, dx, m = abs(lat[1] - lat[0]), abs(lon[1] - lon[0]), 111089.56
        north, south = np.minimum(90, lat + dy / 2), np.maximum(-90, lat - dy / 2)
        band = np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south))
        self.area = (np.deg2rad(dx) * 6.371e6**2 * band)[:, None]
        self.dy = dy * m
        self.dx = (dx * m * (np.cos(np.deg2rad(lat + dy / 2)) + np.cos(np.deg2rad(lat - dy / 2))) / 2)[:, None]
        self.seconds = (ds.time.values - ds.time.values[0]) / np.timedelta64(1, "s")
        self.kept = {}

    def fields(self, i):
        if i not in self.kept:
            d = self.ds.isel(time=i)
            both = lambda n: np.stack([d[f"{n}_lower"].values, d[f"{n}_upper"].values]).astype(float)
            fx, fy = both("fx") * self.dy, both("fy") * self.dx
            east, north = np.zeros_like(fx), np.zeros_like(fy)
            east[..., :-1] = (fx[..., 1:] + fx[..., :-1]) / 2
            north[:, :-1] = (fy[:, 1:] + fy[:, :-1]) / 2
            surface = [d[n].values.astype(float) * self.area for n in ("precip", "evap")]
            self.kept = dict(list(self.kept.items())[-1:]) | {i: (both("s") * self.area, east, north, *surface)}
        return self.kept[i]

    def step(self, i, a, b):
        """The air between the parts a and b (0 to 1) of input interval i."""
        first, last = self.fields(i), self.fields(i + 1)
        at = lambda w, n: first[n] + w * (last[n] - first[n])
        return Air(at(a, 0), at(b, 0), *(at((a + b) / 2, n) for n in (1, 2, 3, 4)))

    def parts(self, i, longest, most=10):
        """How many steps this interval needs, so that no cell gives or gets too much."""
        dt = self.seconds[i + 1] - self.seconds[i]
        need, inner = 1.0, (slice(None), slice(1, -1), slice(1, -1))
        water = np.minimum(self.fields(i)[0], self.fields(i + 1)[0])
        for j in (i, i + 1):
            _, east, north, _, _ = self.fields(j)
            w, n = arrive(east, MOVES["east"]), arrive(north, MOVES["south"])
            out = np.maximum(east, 0) + np.maximum(-w, 0) + np.maximum(n, 0) + np.maximum(-north, 0)
            inn = np.maximum(-east, 0) + np.maximum(w, 0) + np.maximum(-n, 0) + np.maximum(north, 0)
            need = max(need, dt * divide(out, water)[inner].max(), dt * divide(inn, water)[inner].max())
        n = math.ceil(dt / longest)
        return min(max(n, math.ceil(need)), n * most)


def ledgers(weather, start, end, longest=600, mixing=3, backward=False):
    """Yield (input interval, ledger), in the direction of tracking. start, end: input indices."""
    for i in (range(end - 1, start - 1, -1) if backward else range(start, end)):
        n = weather.parts(i, longest)
        dt = (weather.seconds[i + 1] - weather.seconds[i]) / n
        for p in (range(n - 1, -1, -1) if backward else range(n)):
            yield i, make_ledger(weather.step(i, p / n, (p + 1) / n), dt, mixing)


def follow(steps, tag, block=64, shape=None):
    """Follow tagged water. steps: (input interval, Shares), in the direction of tracking.

    tag(i) gives [column, tracer], 0 to 1, or None; tag(None) one of the right shape.
    Many tracers go in blocks that fit in the cache of the processor. Returns kg:
    ground, edge, unexplained and tagged [column, tracer], air [cell, tracer].
    """
    M, N = shape
    ring = np.ones((M, N), bool)
    ring[1:-1, 1:-1] = False
    ring = np.flatnonzero(ring)
    columns, tracers = tag(None).shape
    done = []
    for a in range(0, tracers, block):
        width = min(block, tracers - a)
        air, out = None, None
        for i, s in steps:
            if air is None:
                dtype = s.move.dtype
                air = np.zeros((s.move.shape[0], width), dtype)
                out = {k: np.zeros((columns, width), dtype) for k in ("ground", "edge", "unexplained", "tagged")}
                layers = len(air) // columns
            out["ground"] += s.ground @ air
            out["unexplained"] += s.unexplained @ air
            air = s.move @ air
            part = tag(i)
            if part is not None:
                new = s.new @ part[:, a : a + width].astype(dtype, copy=False)
                air += new
                out["tagged"] += new.reshape(layers, columns, width).sum(axis=0)
            by_layer = air.reshape(layers, columns, width)  # the outer cells: it has left
            out["edge"][ring] += by_layer[:, ring].sum(axis=0)
            by_layer[:, ring] = 0
        done.append(out | {"air": air})
    return {k: np.concatenate([d[k] for d in done], axis=1) for k in done[0]}


def shares(steps, backward, unexplained="own", dtype=np.float64):
    return [(i, make_shares(ledger, backward, unexplained, dtype)) for i, ledger in steps]
