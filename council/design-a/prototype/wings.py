"""Rough versions of what stands on the core, only to try the scripts."""
import copy, json, struct
from types import SimpleNamespace
import numpy as np
import xarray as xr
import model
from data import BASE, DATA, era5, merge, two_layers
from model import Flow, Moved, track
from page import page, share


def read(path):
    old = xr.open_dataset(path)
    missing = {"precip", "evap", "s_lower", "s_upper", "fx_lower", "fy_lower"} - set(old)
    if missing:
        raise ValueError(f"{path} has no {', '.join(sorted(missing))}")
    return two_layers(path)


def film(flow, tag, air=None, backward=False):
    """Every movement of the tagged water, one by one: a slow, readable second route."""
    grid = flow.grid
    n, m = grid.air.size, grid.surfaces[0].size
    now = np.zeros(n) if air is None else (air.values * grid.area).ravel()
    order = range(len(flow.seconds))
    for i in reversed(order) if backward else order:
        here = tag.isel(time=i).values.ravel()
        tables = flow.tables(i)
        for one in reversed(tables) if backward else tables:
            a, b = ("end", "start") if backward else ("start", "end")
            water = sum(np.bincount(getattr(x, a).ravel(), x.kg.ravel(), grid.places) for x in one.moved)
            part = np.concatenate([now / np.maximum(water[:n], 1e-30), here, np.zeros(2 * m)])
            change, went = {}, {}
            for x in one.moved:
                source, goal = getattr(x, a).ravel(), getattr(x, b).ravel()
                kg = x.kg.ravel() * part[source]
                went[x.process] = went.get(x.process, 0) + np.bincount(goal, kg, grid.places)[n:]
                if x.process != "stays":
                    new = np.bincount(goal, kg, grid.places)[:n] - np.bincount(source, kg, grid.places)[:n]
                    change[x.process] = change.get(x.process, 0) + new
            after = now + sum(change.values())
            yield SimpleNamespace(time=i, before=now, after=after, change=change, went=went, matrix=one.matrix)
            now = after


def drops(flow, tag, number, seed=1):
    """The same, with drops: each goes where the table says, by chance. Backward only.
    Returns the evaporation per ground cell, as part of the number of drops."""
    rng, grid = np.random.default_rng(seed), flow.grid
    n, m = grid.air.size, grid.surfaces[0].size
    rain = [one.matrix[:, n:n + m] @ tag.isel(time=i).values.ravel()
            for i in range(len(flow.seconds)) for one in flow.tables(i)]
    chances = np.concatenate(rain); chances = chances / chances.sum()
    born = np.bincount(rng.choice(len(chances), number, p=chances) // grid.places, minlength=len(rain))
    k, place, found = len(rain), np.zeros(0, int), np.zeros(m)
    for i in reversed(range(len(flow.seconds))):
        for one in reversed(flow.tables(i)):
            k -= 1
            columns = one.matrix.tocsc()
            columns.sum_duplicates()
            total = np.concatenate([[0], np.cumsum(columns.data)])
            low, high = total[columns.indptr[place]], total[columns.indptr[place + 1]]
            hit = np.searchsorted(total, low + rng.random(len(place)) * (high - low), side="right") - 1
            place = columns.indices[hit]
            found += np.bincount(place[(place >= n) & (place < n + m)] - n, minlength=m)
            place = place[place < n]
            if born[k]:
                place = np.concatenate([place, rng.choice(grid.places, born[k], p=rain[k] / rain[k].sum())])
    return found / number


def region(where, like, times=1):
    """Where the tag is, 0 to 1: a box [west, south, east, north], a netCDF mask or a shapefile.
    `times` (see `during`) says when."""
    if isinstance(where, (list, tuple)):
        w, s, e, n = where
        lat, lon = like.latitude, like.longitude
        return ((lat > s) & (lat <= n) & (lon >= w) & (lon < e)) * 1.0 * times  # boxes next to each other don't overlap
    if str(where).endswith(".shp"):
        return inside(outlines(where), like) * times
    return xr.open_dataarray(where).drop_vars("time", errors="ignore").fillna(0) * times


def outlines(path):
    """All rings of the polygons in a shapefile. Its layout: ESRI Shapefile Technical Description, 1998."""
    data, at, rings = open(path, "rb").read(), 100, []
    while at < len(data):
        size, kind = struct.unpack(">i", data[at + 4:at + 8])[0] * 2, struct.unpack("<i", data[at + 8:at + 12])[0]
        if kind not in (0, 5, 15, 25):
            raise ValueError(f"{path} has other shapes than polygons")
        if kind:
            parts, points = struct.unpack("<2i", data[at + 44:at + 52])
            first = np.frombuffer(data, "<i4", parts, at + 52)
            xy = np.frombuffer(data, "<f8", 2 * points, at + 52 + 4 * parts).reshape(-1, 2)
            rings += np.split(xy, first[1:])
        at += 8 + size
    return rings


def inside(rings, like):
    """1 for cells with their centre inside: a line to the east crosses the rings an odd number of times."""
    lat, lon = xr.broadcast(like.latitude, like.longitude)
    odd = np.zeros(lat.shape, bool)
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
            if y0 != y1:
                crosses = (y0 > lat.values) != (y1 > lat.values)
                odd ^= crosses & (lon.values < x0 + (lat.values - y0) / (y1 - y0) * (x1 - x0))
    return lat.copy(data=odd * 1.0)


def during(weather, start, stop):
    """1 for the times from start to stop, else 0."""
    time = weather.time
    return ((time >= np.datetime64(start)) & (time <= np.datetime64(stop))) * 1.0


def picture(result, name):
    """A map of one variable, added up over time."""
    from matplotlib.figure import Figure
    figure = Figure(layout="constrained")
    result[name].sum("time").plot(ax=figure.subplots(), cbar_kwargs={"label": f"{name} [kg m-2]"})
    return figure


def layers(weather, sides):
    return merge(weather, {1: [], 2: [0.72], 8: [.95, .9, .85, .75, .65, .5, .3]}.get(sides, sides) if isinstance(sides, int) else sides)


def kg(field, dims=None):
    return (field * field.area).sum(dims)


class World:
    """A moment in some weather, with coloured water in the air. Nothing changes in place:
    every method returns a new world, so an old one is a bookmark."""

    def __init__(self, weather, mixing=3, _flow=None, _now=0, _air=None, _rained=None):
        self.weather, self.mixing = weather, mixing
        self.flow = _flow or Flow(weather, mixing=mixing, longest_step=3600, keep=len(weather.time))
        self.now, self.air = _now, _air or {}  # colour: kg per place
        self.rained_, self.edge, self.lost, self.poured = _rained or {}, {}, {}, {}

    def but(self, **changes):
        new = copy.copy(self)
        new.__dict__.update(changes)
        return new

    @property
    def finished(self):
        return self.now == len(self.flow.seconds)

    def chance(self, hole):
        """For all water in the air now: the chance that it rains in the hole before the end."""
        water = self.weather.water.isel(time=self.now, drop=True)
        return self.flow.track(rain=hole, start=self.now, total=True).air / water

    def pour(self, colour, part):
        water = self.weather.water.isel(time=self.now) * self.flow.grid.area
        new = (water * part).transpose("layer", "latitude", "longitude").values.reshape(-1, 1)
        zero = np.zeros((self.flow.grid.shape[1] * self.flow.grid.shape[2], 1))
        return self.but(air=self.air | {colour: self.air.get(colour, 0 * new) + new},
                        poured=self.poured | {colour: self.poured.get(colour, 0) + new.sum()},
                        rained_={colour: zero} | self.rained_, edge={colour: zero} | self.edge, lost={colour: zero} | self.lost)

    def step(self):
        air = np.concatenate(list(self.air.values()), axis=1)
        n, m = self.flow.grid.air.size, len(self.rained_[next(iter(self.air))])
        rain = edge = lost = 0
        for one in self.flow.tables(self.now):
            arriving = self.flow.step(one.matrix, air, np.zeros((m, air.shape[1])))
            air = arriving[:n]
            rain, edge, lost = (old + new for old, new in zip((rain, edge, lost), np.split(arriving[n:], 3)))
        add = lambda old, new: {c: old[c] + new[:, [k]] for k, c in enumerate(self.air)}
        return self.but(now=self.now + 1, air={c: air[:, [k]] for k, c in enumerate(self.air)},
                        rained_=add(self.rained_, rain), edge=add(self.edge, edge), lost=add(self.lost, lost))

    def play(self):
        world = self
        while not world.finished:
            world = world.step()
        return world

    def fork(self, weather):
        return self.but(weather=weather, flow=Flow(weather, mixing=self.mixing, longest_step=3600, keep=len(weather.time)))

    def rained(self, hole, colour):
        return float((self.rained_[colour][:, 0] * hole.values.ravel()).sum() / self.poured[colour])

    def balance(self, colour):
        total = self.poured[colour]
        return {"rained": self.rained_[colour].sum() / total, "air": self.air[colour].sum() / total,
                "edge": self.edge[colour].sum() / total, "unexplained": self.lost[colour].sum() / total}


# --- The exam: known answers, each with a deliberate mistake that it must notice ---------

def made_up(water=20.0, east=0, north=0, rain=0, evaporation=0, layers=1, days=1,
            latitude=np.arange(10, -10.5, -0.5), longitude=np.arange(0, 20.5, 0.5)):
    lat, lon = latitude, longitude
    time = np.datetime64("2000-01-01", "ns") + np.arange(24 * days + 1) * np.timedelta64(1, "h")
    c = {"time": time, "latitude": lat, "longitude": lon}
    level = xr.DataArray(np.ones((len(time), layers, len(lat), len(lon))), dims=("time", "layer", "latitude", "longitude"), coords=c)
    flat = level.isel(layer=0, drop=True)
    return xr.Dataset({"water": water * level, "east": east * level, "north": north * level,
                       "rain": rain * flat, "evaporation": evaporation * flat})


def _turnover(track):
    r = 10 / 86400
    air = track(made_up(rain=r, evaporation=r), evaporation=1.0).air.mean() / 20
    return float(air), 1 - np.exp(-0.5)

def _distance(track, which):
    w = made_up(**{which: 5 * 20.0})
    axis = {"east": w.longitude, "north": w.latitude}[which]
    begin = {"east": 5, "north": -5}[which]
    puff = track(w, evaporation=None, air=w.water.isel(time=0, drop=True) * (axis == begin) * (abs(w.latitude) < 3)).air
    if which == "north":
        puff = track(w, air=w.water.isel(time=0, drop=True) * (axis == begin)).air
    puff = puff * puff.area
    return float((puff * axis).sum() / puff.sum()) - begin, 5 * 86400 / 111195

def _mixing(track):
    """Two layers of 10 mm, with 8 mm a day down: rain 0, evaporation 0, water moves down."""
    w = made_up(water=10.0, layers=2)
    hours = xr.DataArray(np.arange(25) / 24, dims="time", coords={"time": w.time})
    w["water"] = w.water + xr.DataArray([4.0, -4.0], dims="layer") * hours
    air = track(w, air=w.water.isel(time=0, drop=True) * xr.DataArray([0.0, 1.0], dims="layer")).air
    # d(tagged below)/dt = f [c_up (1 + k) - k c_low]; integrated finely here, apart from the model
    low, up, s0, s1, f, n = 0.0, 10.0, 10.0, 10.0, 4.0, 200000
    for _ in range(n):
        move = (f * (up / s1) + 3 * f * (up / s1 - low / s0)) / n
        low, up, s0, s1 = low + move, up - move, s0 + f / n, s1 - f / n
    return float(air.isel(layer=0).mean()), low

def _both_ways(track):
    w = two_layers()
    a, b = region([5, 47, 8, 50], w), region([2, 49, 6, 53], w)
    return float(kg(track(w, rain=a).evaporation * b)), float(kg(track(w, evaporation=b).rain * a))


def change(process, factor):
    """The same model, with one process wrong."""
    def broken(*args, **kwargs):
        original = model.movements
        try:
            model.movements = lambda *a: [m._replace(kg=m.kg * factor) if m.process == process else m for m in original(*a)]
            return track(*args, **kwargs)
        finally:
            model.movements = original
    return broken


def exam(track=track):
    cases = {
        "rain and evaporation": (_turnover, 0.01, "half the rain", ("rain", 0.5)),
        "wind from the west": (lambda t: _distance(t, "east"), 0.02, "half the wind", ("wind", 0.5)),
        "wind from the south": (lambda t: _distance(t, "north"), 0.02, "half the wind", ("wind", 0.5)),
        "layers and mixing": (_mixing, 0.02, "no mixing", None),
        "both directions agree": (_both_ways, 1e-9, "backward uses the wrong water", "swap"),
    }
    def no_mixing(*a, **k):
        return track(*a, **k | {"mixing": 0})
    def swapped(*a, **k):
        original = Flow.step
        def wrong(self, matrix, tagged, where, backward=False):
            if backward:  # divide by the water at the start, as if tracking forward
                end, start = (np.maximum(matrix.sum(axis=i)[: len(tagged), None], 1e-30) for i in (0, 1))
                tagged = tagged / start * end
            return original(self, matrix, tagged, where, backward)
        try:
            Flow.step = wrong
            return track(*a, **k)
        finally:
            Flow.step = original
    report = []
    for name, (case, allowed, broken_part, how) in cases.items():
        ok = lambda t: abs(np.divide(*case(t)) - 1) < allowed
        broken = no_mixing if how is None else swapped if how == "swap" else change(*how)
        found, expected = case(track)
        report.append(SimpleNamespace(name=name, found=found, expected=expected, allowed=allowed, passes=ok(track),
                                      broken_part=broken_part, notices=not ok(broken)))
    return report


def fewer_layers(weather, sides):
    return layers(weather, sides)


def kvf(strength):
    return model.kvf(strength)


def toy_weather(cells, water, moves, steps):
    """A row of cells (three, so that it is a grid) in which `moves` of the water goes east per hour."""
    lat, lon = np.array([1.0, 0, -1]), np.arange(cells) * 1.0
    weather = made_up(water, latitude=lat, longitude=lon)
    grid = model.Grid(weather)
    east = moves * water * grid.area[1, 0] / grid.east_side / 3600
    # the rows are not equally wide; make the flux fit the middle one, and look only there
    return weather.assign(east=weather.east + east).isel(time=slice(0, steps + 1))


PROCESSES = {
    "wind": ("(flux + flux of neighbour) / 2 * side", "The wind carries water to the next cell."),
    "edge": ("flux * side", "Water enters or leaves the domain."),
    "rain": ("rain * water / water in column", "Rain falls from all layers."),
    "evaporation": ("evaporation", "Water from the ground enters the lowest layer."),
    "repair": ("- ease * difference in height", "The smallest movements that bring water to where it is missing."),
    "unexplained": ("change - all of the above", "The data gains or loses water without a reason."),
    "layers": ("what a layer still misses", "Air rises or sinks, so that every layer has the right amount."),
    "mixing": ("kvf * |layers|", "Turbulence swaps water between layers. 3 has no known reason."),
}


def explain(step, flow, latitude, longitude, layer=0):
    w = flow.weather
    j, i = abs(w.latitude.values - latitude).argmin(), abs(w.longitude.values - longitude).argmin()
    cell = flow.grid.air[layer, j, i]
    lines = [f"before {step.before[cell]:14.4g} kg"] + [f"{k:12} {v[cell]:+14.4g}" for k, v in step.change.items()]
    return "\n".join(lines + [f"after  {step.after[cell]:14.4g} kg"])


def imagine(weather, rain=None, evaporation=None):
    """Weather with other rain or evaporation, and books that still close: water that doesn't rain
    stays in its column, and water that doesn't evaporate is missing there. The wind doesn't react."""
    new = weather.assign(rain=weather.rain if rain is None else rain,
                         evaporation=weather.evaporation if evaporation is None else evaporation)
    hours = (weather.time.diff("time") / np.timedelta64(1, "s")).reindex(time=weather.time, fill_value=0)
    def since(rate):  # kg m-2 since the start; between two times, a rate changes linearly
        return ((rate + rate.shift(time=1, fill_value=0)) / 2 * hours).cumsum("time")
    share = weather.water / weather.water.sum("layer")
    ground = xr.DataArray(np.arange(weather.sizes["layer"]) == 0, dims="layer")
    water = weather.water + since(weather.rain - new.rain) * share - since(weather.evaporation - new.evaporation) * ground
    if (water <= 0).any():
        raise ValueError("somewhere there is less water in the air than you take away")
    return new.assign(water=water.transpose(*weather.water.dims))


def fewer_cells(weather, n=2):
    """Blocks of n x n cells as one cell: means, weighted by the area."""
    weight = np.cos(np.radians(weather.latitude))
    block = lambda x: x.coarsen(latitude=n, longitude=n, boundary="trim")
    return block(weather * weight).mean() / block(weight.broadcast_like(weather.rain.isel(time=0, drop=True))).mean()
