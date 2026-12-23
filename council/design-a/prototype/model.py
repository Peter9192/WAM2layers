"""The whole model: a table of moved water.

For every step in time, `table` writes down how many kilograms of water went from one
place to another. A place is a grid cell of the air, the ground, the edge of the domain, or
"unexplained": what the weather data gains or loses without a reason. Every row and
column adds up:

    row of an air cell     = the water in it at the start of the step
    column of an air cell  = the water in it at the end of the step

Water in a place is well mixed. So the tagged part of a movement is the tagged part of the
place that it comes from (forward), or goes to (backward):

    forward:   arriving = table.T @ (tagged / water at the start)
    backward:  arriving = table   @ (tagged / water at the end)

That is the model. The rest of this file fills the table, and reads the answer.

Weather is an xarray dataset with a regular grid, latitude decreasing, layer 0 at the ground:
    water                kg m-2       (time, layer, latitude, longitude)
    east, north          kg m-1 s-1   (time, layer, latitude, longitude)
    rain, evaporation    kg m-2 s-1   (time, latitude, longitude), both positive
"""

from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy.sparse import coo_array, csr_array, diags_array
from scipy.sparse.linalg import splu

RADIUS = 6.371e6  # of the earth [m]
FIELDS = ["water", "east", "north", "rain", "evaporation"]


class Moved(NamedTuple):
    """One process: `kg` of water went `start` -> `end` (numbers of places)."""

    process: str
    start: np.ndarray
    end: np.ndarray
    kg: np.ndarray


class Table(NamedTuple):
    """One step: all movements added up in a sparse matrix [from, to] in kg, and one by one."""

    matrix: csr_array
    moved: list


class Grid:
    """Sizes of the cells, and a number for every place."""

    def __init__(self, weather):
        lat, lon = (np.radians(weather[n].values.astype(float)) for n in ("latitude", "longitude"))
        self.shape = tuple(weather.water.sizes[n] for n in ("layer", "latitude", "longitude"))
        d_lat, d_lon = lat[0] - lat[1], lon[1] - lon[0]
        sides = np.clip(np.append(lat + d_lat / 2, lat[-1] - d_lat / 2), -np.pi / 2, np.pi / 2)
        self.area = (RADIUS**2 * d_lon * -np.diff(np.sin(sides)))[:, None]  # [m2]
        self.east_side = RADIUS * d_lat  # length of the side in the east [m]
        self.north_side = (RADIUS * d_lon * np.cos(sides))[:, None]  # north of row 0, 1, ... [m]
        self.round = np.isclose(d_lon * len(lon), 2 * np.pi)  # all the way around the earth
        n, m = np.prod(self.shape), np.prod(self.shape[1:])
        self.air = np.arange(n).reshape(self.shape)
        self.surfaces = np.arange(n, n + 3 * m).reshape(3, *self.shape[1:])  # ground, edge, unexplained
        self.places = n + 3 * m
        self.order, self.solvers = None, {}

    def repair(self, missing, reach):
        """Movements between neighbouring columns that bring water to where it is missing [kg].

        They are the smallest that do so, but only within about `reach` metres. Differences
        over longer distances stay unexplained. Returns eastward and southward movements.
        """
        ny, nx = missing.shape
        if reach not in self.solvers:
            number = np.arange(ny * nx).reshape(ny, nx)
            east = self.east_side / (self.area / self.east_side)  # length of the side / distance
            south = self.north_side[1:-1] / self.east_side
            pairs = [(number, np.roll(number, -1, 1), east + 0 * missing), (number[:-1], number[1:], south + 0 * missing[1:])]
            if not self.round:
                pairs[0][2][:, -1] = 0
            a, b, ease = (np.concatenate([p[i].ravel() for p in pairs]) for i in range(3))
            flow = coo_array((np.r_[ease, -ease], (np.r_[a, b], np.r_[a, a])), shape=2 * (ny * nx,))
            back = coo_array((np.r_[ease, -ease], (np.r_[b, a], np.r_[b, b])), shape=2 * (ny * nx,))
            own = diags_array(np.repeat(self.area[:, 0], nx) / reach**2)
            self.solvers[reach] = splu((flow + back + own).tocsc()), pairs[0][2], pairs[1][2]
        solver, east, south = self.solvers[reach]
        height = solver.solve(-missing.ravel()).reshape(ny, nx)  # water flows down from here
        return east * (height - np.roll(height, -1, 1)), south * (height[:-1] - height[1:])

    def matrix(self, moved):
        """Add up all movements in a sparse matrix. They always come in the same order."""
        if self.order is None:
            start, end = (np.concatenate([m[i].ravel() for m in moved]) for i in (1, 2))
            self.order = np.lexsort((end, start))
            self.column = end[self.order].astype("int32")
            self.row = np.append(0, np.bincount(start, minlength=self.places).cumsum()).astype("int32")
        kg = np.concatenate([m.kg.ravel() for m in moved])[self.order]
        return csr_array((kg, self.column, self.row), shape=(self.places, self.places))


def kvf(strength):
    """Mixing between layers [kg m-2 s-1], as `strength` times the net flux. 3 has no known reason."""
    return lambda water, down: strength * abs(down)


def movements(grid, start, end, east, north, rain, evaporation, seconds, reach):
    """Yield every process in one step, except mixing.

    `start` and `end` are the water in the air [kg]; the rest is weather halfway the step.
    """
    air = grid.air
    ground, edge, unknown = (np.broadcast_to(p, grid.shape) for p in grid.surfaces)

    def net(process, a, b, kg):  # from a to b if positive, from b to a if negative
        yield Moved(process, a, b, np.maximum(kg, 0))
        yield Moved(process, b, a, np.maximum(-kg, 0))

    # Wind, through the side between two cells: the mean of the fluxes in both. At the edge
    # of the domain: the flux in the last cell.
    first, last = (east[..., -1:], east[..., :1]) if grid.round else (east[..., :1], east[..., -1:])
    x = np.concatenate([first, east, last], axis=2)
    x = (x[..., 1:] + x[..., :-1]) / 2 * grid.east_side * seconds
    y = np.concatenate([north[:, :1], north, north[:, -1:]], axis=1)
    y = -(y[:, 1:] + y[:, :-1]) / 2 * grid.north_side * seconds  # southward
    yield from net("wind", air[..., :-1], air[..., 1:], x[..., 1:-1])
    yield from net("wind", air[:, :-1], air[:, 1:], y[:, 1:-1])
    if grid.round:
        yield from net("wind", air[..., -1], air[..., 0], x[..., -1])
    else:
        yield from net("edge", edge[..., 0], air[..., 0], x[..., 0])
        yield from net("edge", air[..., -1], edge[..., -1], x[..., -1])
    yield from net("edge", edge[:, 0], air[:, 0], y[:, 0])
    yield from net("edge", air[:, -1], edge[:, -1], y[:, -1])

    # Rain falls from all layers, in proportion to their water. Evaporation enters the lowest.
    part = (start + end) / np.maximum((start + end).sum(axis=0), 1e-30)
    rain = rain * grid.area * seconds * part
    evaporation = evaporation * grid.area * seconds
    yield Moved("rain", air, ground, rain)
    yield Moved("evaporation", ground[0], air[0], evaporation)

    # What is still missing came from other layers, or has no explanation. The balance of the
    # whole column tells how much has none; it is divided in proportion to the water.
    missing = end - start + np.diff(x, axis=2) + np.diff(y, axis=1) + rain
    missing[0] -= evaporation
    if reach:
        x, y = grid.repair(missing.sum(axis=0), reach)
        x = x * (part + np.roll(part, -1, axis=2)) / 2
        y = y * (part[:, 1:] + part[:, :-1]) / 2
        yield from net("repair", air, np.roll(air, -1, axis=2), x)
        yield from net("repair", air[:, :-1], air[:, 1:], y)
        missing += x - np.roll(x, 1, axis=2)
        missing[:, :-1] += y
        missing[:, 1:] -= y
    unexplained = missing.sum(axis=0) * part
    yield from net("unexplained", unknown, air, unexplained)
    down = np.cumsum(missing - unexplained, axis=0)[:-1]  # out of layer 1, 2, ...
    yield from net("layers", air[1:], air[:-1], down)


def table(grid, start, end, east, north, rain, evaporation, seconds, mixing, reach):
    """The table of one step.

    Returns the table, and the largest part of its water that a cell gives away. Above 1 the
    step is too long, and there is no table.
    """
    start, end = start * grid.area, end * grid.area
    moved = list(movements(grid, start, end, east, north, rain, evaporation, seconds, reach))
    out = np.zeros(grid.places)
    for m in moved:
        out += np.bincount(m.start.ravel(), m.kg.ravel(), grid.places)
    stays = start - out[grid.air]
    if (stays < 0).any():
        return None, (out[grid.air][stays < 0] / np.maximum(start[stays < 0], 1e-30)).max()

    # Mixing carries as much up as down, so it changes no balance. It can't do more than mix
    # completely what stays; a layer in the middle shares that between both its sides.
    if grid.shape[0] > 1:
        down = moved[-2].kg - moved[-1].kg
        mixed = mixing(start / grid.area, down / grid.area / seconds) * grid.area * seconds
        free = stays / min(grid.shape[0] - 1, 2)
        complete = free[1:] * free[:-1] / np.maximum(free[1:] + free[:-1], 1e-30)
        mixed = np.minimum(mixed, complete)
        moved.append(Moved("mixing", grid.air[1:], grid.air[:-1], mixed))
        moved.append(Moved("mixing", grid.air[:-1], grid.air[1:], mixed))
        stays[1:] -= mixed
        stays[:-1] -= mixed
    moved.append(Moved("stays", grid.air, grid.air, stays))
    return Table(grid.matrix(moved), moved), 1


class Flow:
    """The tables of all steps in some weather. They don't depend on what is tagged.

    Arguments:
        mixing: the strength for `kvf`, or a function (water, down) -> kg m-2 s-1
        longest_step: in seconds. A step is split where a cell would give away more than it has.
        reach: how far missing water may come from, in metres; 0 leaves all of it unexplained
        keep: how many tables to keep in memory
    """

    def __init__(self, weather, mixing=3, reach=300e3, longest_step=600, keep=0):
        self.weather, self.grid = weather, Grid(weather)
        self.mixing = mixing if callable(mixing) else kvf(mixing)
        self.reach, self.longest_step, self.keep = reach, longest_step, keep
        self.seconds = np.diff(weather.time.values) / np.timedelta64(1, "s")
        self.read, self.kept, self.splits = {}, {}, {}

    def at(self, i):
        """The weather at input time i, as arrays."""
        if i not in self.read:
            now = self.weather.isel(time=i).transpose("layer", "latitude", "longitude", ...)
            self.read = {k: v for k, v in self.read.items() if abs(k - i) == 1}
            self.read[i] = [now[name].values.astype(float) for name in FIELDS]
        return self.read[i]

    def tables(self, i):
        """The tables between input times i and i + 1, in the order of time."""
        if i in self.kept:
            return self.kept[i]
        a, b = self.at(i), self.at(i + 1)
        n, worst = int(np.ceil(self.seconds[i] / self.longest_step)), 1
        while True:
            seconds, tables = self.seconds[i] / n, []
            for k in range(n):
                t0, half, t1 = k / n, (k + 0.5) / n, (k + 1) / n
                now = [x + half * (y - x) for x, y in zip(a[1:], b[1:])]
                start, end = (a[0] + t * (b[0] - a[0]) for t in (t0, t1))
                one, worst = table(
                    self.grid, start, end, *now, seconds, self.mixing, self.reach
                )
                if one is None:
                    break
                tables.append(one)
            else:
                break
            n = max(n + 1, int(np.ceil(n * min(worst, 4))))
            if seconds < 5:
                raise ValueError(f"steps of {seconds:.1f} s are still too long, after time {i}")
        self.splits[i] = n
        if len(self.kept) < self.keep:
            self.kept[i] = tables
        return tables

    def prepare(self):
        """Work out all tables now. Useful with `keep`."""
        self.kept = {}
        for i in range(len(self.seconds)):
            self.tables(i)

    def step(self, matrix, tagged, where, backward=False):
        """Move the tagged water [kg, (air, tracer)] one step; `where` is the tagged part of
        the ground's water (ground, tracer). Returns what arrives in all places."""
        if backward:
            matrix = matrix.T
        water = matrix.sum(axis=1).reshape(-1, 1)[: len(tagged)]
        n = self.grid.shape[1] * self.grid.shape[2]
        nothing = np.zeros((2 * n, tagged.shape[1]))
        part = np.concatenate([tagged / np.where(water > 0, water, 1), where, nothing])
        return matrix.T @ part

    def track(self, rain=None, evaporation=None, air=None, total=False, start=0, stop=None):
        """Follow rain back to its origins, or evaporation (or water in the air) forward.

        Arguments:
            rain, evaporation: which part of it is tagged, 0 to 1, with any of the dimensions
                time, latitude, longitude. An interval gets the value at its start. Every other
                dimension is a tracer.
            air: tagged water to start with [kg m-2], such as `air` of an earlier result
            total: only keep the sum over time (saves memory with many tracers)
            start, stop: begin and end at these input times (numbers)

        Returns:
            a dataset in kg m-2. Per interval: evaporation (or rain), edge, unexplained, and
            tagged. At the end: air. Together: air at the end + the first three = tagged + air at the start.
        """
        weather, grid, backward = self.weather, self.grid, rain is not None
        surface, layers = ("latitude", "longitude"), ("layer", "latitude", "longitude")
        zero = xr.zeros_like(weather.rain.isel(time=0, drop=True).load())
        where = xr.DataArray(rain if backward else 0 if evaporation is None else evaporation)
        where = (where + zero).transpose("time", *surface, ..., missing_dims="ignore").fillna(0)
        extra = [d for d in where.dims if d not in ("time", *surface)]
        if air is not None:
            air = air.transpose(*layers, ...)
            extra = extra or [d for d in air.dims if d not in layers]
        sizes = [where.sizes.get(d) or air.sizes[d] for d in extra]
        m, n = zero.size, int(np.prod(sizes, dtype=int))

        def columns(field, places):  # one row per place, one column per tracer
            return np.broadcast_to(field.values.reshape(places, -1), (places, n))

        area = np.repeat(grid.area[:, 0], grid.shape[2])[:, None]  # one row per column of air
        area_air = np.tile(area, (grid.shape[0], 1))
        tagged = np.zeros((grid.air.size, n))
        if air is not None:
            tagged = columns(air, grid.air.size) * area_air

        order = range(len(self.seconds))[start:stop]
        names = ["evaporation" if backward else "rain", "edge", "unexplained", "tagged"]
        result = {name: np.zeros((1 if total else len(order), m, n)) for name in names}
        for i in reversed(order) if backward else order:
            here = columns(where.isel(time=i) if "time" in where.dims else where, m)
            tables = self.tables(i)
            for matrix, _ in reversed(tables) if backward else tables:
                arriving = self.step(matrix, tagged, here, backward)
                tagged = arriving[: grid.air.size]
                for k, name in enumerate(names[:3]):
                    result[name][0 if total else i - start] += arriving[grid.air.size + k * m :][:m]
                new = matrix.sum(axis=0 if backward else 1)[grid.surfaces[0].ravel()]
                result["tagged"][0 if total else i - start] += new[:, None] * here
        coords = {"time": weather.time[order][: 1 if total else None], **{d: weather[d] for d in surface}}
        coords |= {d: where[d] for d in extra if d in where.coords}
        shape = [*grid.shape[1:], *sizes]
        dims = ("time", *surface, *extra)
        data = {k: (dims, (v / area).reshape(-1, *shape)) for k, v in result.items()}
        data["air"] = ((*layers, *extra), (tagged / area_air).reshape(grid.shape[0], *shape))
        return xr.Dataset(data, coords).assign_coords(area=("latitude", grid.area[:, 0]))


def track(weather, rain=None, evaporation=None, air=None, total=False,
          mixing=3, reach=300e3, longest_step=600):
    """See `Flow` for the last three, and `Flow.track` for the rest. All settings are
    written out here, so that a record of the call contains them, defaults too."""
    return Flow(weather, mixing, reach, longest_step).track(rain, evaporation, air, total)
