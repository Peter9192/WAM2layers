"""A world to play with: pour coloured water in the air, follow it, rewind, change the weather.

    world = World(Flow(forcing, longest_step=900, keep=True))
    tee = world.chance(hole).outside(near).best()  # the caddy looks backward
    world.pour(tee, colour="blue", fraction=0.1)
    world.play()
    world.rained(hole, "blue")  # equal to the chance: the same moves in both directions

`share` puts the moves themselves in a page, rounded. The page only multiplies and adds, so
anybody can play in it without Python, and it contains no physics.
"""

import base64
import copy
import gzip
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from .. import moves as numpy_engine
from ..flow import RADIUS, Flow
from ..forcing import open_forcing
from ..moves import EAST, ratio
from ..regions import region


@dataclass(frozen=True)
class Spot:
    """One cell of the air, by its place."""

    layer: int
    latitude: float
    longitude: float

    def at(self, **change):
        """The same spot, but for example at another longitude or layer."""
        return replace(self, **change)

    def __str__(self):
        height = "low" if self.layer == 0 else "high"
        return f"{self.latitude:g}N {self.longitude:g}E, {height}"


@dataclass(frozen=True)
class Chance:
    """For all water in the air at one moment: the chance, 0 to 1, that it rains in the hole."""

    values: np.ndarray  # [layer, latitude, longitude]
    grid: xr.Dataset

    def outside(self, region):
        """No chance inside a region, for example close to the hole."""
        return replace(self, values=np.where(region.values > 0, 0, self.values))

    def best(self):
        layer, row, column = np.unravel_index(self.values.argmax(), self.values.shape)
        place = self.grid.latitude.values[row], self.grid.longitude.values[column]
        return Spot(int(layer), *map(float, place))

    def at(self, spot):
        return float(self.values[cell(self.grid, spot)])


def cell(grid, spot):
    """The numbers (layer, row, column) of the cell that a spot is in."""
    place = []
    for name in ("latitude", "longitude"):
        centres = grid[name].values
        away = abs(centres - getattr(spot, name))
        if away.min() > abs(centres[1] - centres[0]):
            raise ValueError(f"{spot} is not on the map")
        place.append(int(away.argmin()))
    return spot.layer, *place


@dataclass
class World:
    """A moment in some weather, with coloured water in the air. A colour is a tag.

    A step is one interval of the forcing. The arrays never change in place, so `save` is
    cheap and an old world stays as it was.
    """

    flow: Flow
    now: int = 0  # number of the time in the forcing
    air: dict = field(default_factory=dict)  # colour: kg [layer, latitude, longitude]
    rain: dict = field(default_factory=dict)  # colour: kg that rained out so far, [lat, lon]
    edge: dict = field(default_factory=dict)  # colour: kg that left the map, [lat, lon]
    poured: dict = field(default_factory=dict)  # colour: kg

    @property
    def finished(self):
        return self.now == len(self.flow.seconds)

    @property
    def hour(self):
        """Hours since the start of the weather."""
        return float(sum(self.flow.seconds[: self.now]) / 3600)

    def chance(self, hole, stop=None):
        """Play the film backward from the end to now, and see which water rains in the hole.

        stop: end at this number of a time in the forcing, instead of the last one
        """
        shape = self.flow.forcing.water.shape[1:]
        chance, tag = np.zeros((*shape, 1)), hole.values[..., None]
        for i in reversed(range(len(self.flow.seconds))[self.now : stop]):
            for step in reversed(self.flow.moves(i)):
                chance = numpy_engine.backward(step, chance, tag, no_books())
        return Chance(chance[..., 0], self.flow.forcing)

    def pour(self, spot, colour, fraction=0.1):
        """Colour a part of the water at a spot."""
        if not 0 < fraction <= 1:
            raise ValueError("Colour a fraction of the water, more than 0 and at most 1")
        here = cell(self.flow.forcing, spot)
        water = self.flow.forcing.water.values[self.now].astype(float) * self.flow.area
        new = np.zeros_like(water)
        new[here] = fraction * water[here]
        self.air = self.air | {colour: self.air.get(colour, 0) + new}
        self.poured = self.poured | {colour: self.poured.get(colour, 0) + new.sum()}
        for name in ("rain", "edge"):
            setattr(self, name, {colour: np.zeros(new.shape[1:])} | getattr(self, name))

    def step(self):
        """To the next time of the forcing, all colours at once."""
        if self.finished:
            raise ValueError("The weather has ended")
        if self.air:
            air = np.stack(list(self.air.values()), -1)
            books = {n: 0 for n in no_books()}
            for step in self.flow.moves(self.now):
                air = numpy_engine.forward(step, air, 0, books)
            for k, colour in enumerate(self.air):
                self.air = self.air | {colour: air[..., k]}
                self.rain = self.rain | {colour: self.rain[colour] + books["found"][..., k]}
                self.edge = self.edge | {colour: self.edge[colour] + books["edge"][..., k]}
        self.now += 1

    def play(self):
        while not self.finished:
            self.step()

    def save(self):
        """This moment. Later steps don't change it."""
        return copy.copy(self)

    def fork(self, forcing=None):
        """Another future from this moment, in the same weather or in other weather."""
        other = self.save()
        if forcing is not None:
            old = self.flow
            other.flow = Flow(forcing, old.mixing, old.longest_step, old.keep)
        return other

    def look(self):
        """What there is to see: per colour the water in all layers together, and the rain."""
        colours = {c: air.sum(0) for c, air in self.air.items()}
        return SimpleNamespace(hour=self.hour, colours=colours, rain=self.rain)

    def rained(self, hole, colour):
        """The part of a colour that rained in the hole."""
        return float((self.rain[colour] * hole.values).sum() / self.poured[colour])

    def balance(self, colour):
        """Where a colour is now, in parts of what was poured."""
        places = dict(rained=self.rain, air=self.air, edge=self.edge)
        total = self.poured[colour]
        return SimpleNamespace(**{n: float(x[colour].sum() / total) for n, x in places.items()})

    def share(self, path, hole, name="one day"):
        """This weather as one page that works without Python and internet; see `share`."""
        end = len(self.flow.seconds)
        course = dict(name=name, hole=hole, near=around(hole, 200), start=0, stop=end)
        return share(self.flow, [course], path)


def no_books():
    """Room for totals that nobody needs."""
    return dict.fromkeys(("found", "edge", "appeared", "vanished", "tagged"), 0)


def around(hole, km):
    """All cells within some distance of the middle of the hole: no shots from there."""
    lat, lon = (np.deg2rad(hole[n]) for n in ("latitude", "longitude"))
    y, x = (float((c * hole).sum() / hole.sum()) for c in (lat, lon))
    cosine = np.sin(lat) * np.sin(y) + np.cos(lat) * np.cos(y) * np.cos(lon - x)
    near = np.arccos(cosine.clip(-1, 1)) * RADIUS / 1000 < km
    return xr.where((hole > 0) | near, 1.0, 0.0).transpose("latitude", "longitude")


def imagine(forcing, rain=None, evaporation=None):
    """Weather with other rain or evaporation, in which the books still close.

    Water that doesn't rain stays in its column, and water that doesn't evaporate is missing
    there. If only the rain changed, its water would come back as "vanished": a drought in name
    only. The wind doesn't react, so this is a game and not a forecast.
    """
    new = {"rain": rain, "evaporation": evaporation}
    new = {n: forcing[n] * 0 + (forcing[n] if x is None else x) for n, x in new.items()}
    seconds = np.append(0, np.diff(forcing.time.values) / np.timedelta64(1, "s"))
    seconds = xr.DataArray(seconds, dims="time")

    def more(name):  # kg m-2 since the start; the first value of a rate is never used
        change = (new[name] - forcing[name]) * seconds
        return change.where(seconds > 0, 0).cumsum("time")

    part = forcing.water / forcing.water.sum("layer")
    lowest = xr.DataArray(np.arange(forcing.sizes["layer"]) == 0, dims="layer")
    water = forcing.water - more("rain") * part + more("evaporation") * lowest
    if (water < 0).any():
        raise ValueError("Somewhere there is less water in the air than you take away")
    water = water.transpose(*forcing.water.dims)
    result = forcing.assign(water=water, **new)
    for name in ("water", "rain", "evaporation"):
        result[name].attrs = forcing[name].attrs
    return result


# The page. Where tagged water goes in an hour, as parts of the water in each cell, rounded.

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MOST_ERROR = 0.001  # in the score, so 0.1 percentage point
WAYS = ("east", "west", "south", "north", "up", "down", "rain", "edge")
# way: (axis, how far to roll an array to see what is in the cell where the way leads)
NEIGHBOUR = dict(east=(2, -1), west=(2, 1), south=(1, -1), north=(1, 1), up=(0, -1), down=(0, 1))


def ways(moves):
    """The part of the water in each cell that goes each way in a step, [way, layer, lat, lon].

    What stays is the rest. Water that vanishes leaves its tag behind, so it isn't a way.
    """
    kg = np.zeros((len(WAYS), *moves.before.shape))
    first = {EAST: 0, EAST - 1: 2, EAST - 2: 4}  # axis: number of the way there
    for axis, on, back in moves.between.values():
        kg[first[axis]] += on
        kg[first[axis] + 1] += np.roll(back, 1, axis)
    kg[-2:] = moves.rain, moves.edge_out
    return ratio(kg, moves.kept)


def rounded(parts):
    """Parts of all steps as whole numbers from 0 to 255, [step, way, layer, lat, lon], and what 255 is.

    The square root keeps small parts accurate too. Only every cell's own parts are rounded,
    so no water gets lost: what doesn't leave, stays.
    """
    top = parts.max(axis=(0, 2, 3, 4))
    root = np.sqrt(ratio(parts, top[:, None, None, None]))
    numbers = np.round(255 * root).astype("u1")
    # Rounding up may ask more than there is, in a cell that loses nearly all its water
    for _ in range(len(WAYS)):
        too_much = unpack(numbers, top).sum(axis=1, keepdims=True) > 1
        if not too_much.any():
            break
        numbers -= (too_much & (numbers > 0)).astype("u1")
    return numbers, top


def unpack(numbers, top):
    return top[:, None, None, None] * (numbers / 255.0) ** 2


def rounded_chance(numbers, top, hole):
    """World.chance again, from the numbers in the page and with the arithmetic of the page."""
    chance = np.zeros(numbers.shape[2:])
    for step in numbers[::-1]:
        parts = dict(zip(WAYS, unpack(step, top)))
        goal = {way: np.roll(chance, by, axis) for way, (axis, by) in NEIGHBOUR.items()}
        goal |= {"rain": hole.values, "edge": 0}
        chance = chance + sum(parts[way] * (goal[way] - chance) for way in WAYS)
    return chance


def share(flow, courses, path):
    """Write a page to play in, with the moves inside. Returns its path.

    Before it writes, it compares the page with the model: for every place on the map and
    every hole, the score of a shot. The page says how much the two differ at most.

    courses: a list of dicts with a name, the hole and near (regions: where it should rain,
        and where you may not pour), and start and stop (numbers of times in the forcing)
    """
    forcing = flow.forcing
    if flow.wraps:
        raise ValueError("A page can't hold a whole globe")
    steps = [ways(m) for i in range(len(flow.seconds)) for m in flow.moves(i)]
    numbers, top = rounded(np.array(steps))
    counts = [flow.steps[i] for i in range(len(flow.seconds))]
    first = np.append(0, np.cumsum(counts))  # the step at which each interval starts
    seconds = np.repeat(flow.seconds / counts, counts)
    since = (np.append(0, np.cumsum(seconds)) * 1000).astype("timedelta64[ms]")
    times = np.datetime_as_string(forcing.time.values[0] + since, unit="m").tolist()
    lat, lon = forcing.latitude.values, forcing.longitude.values

    def cells(region):
        return np.flatnonzero(region.values).tolist()

    holes = [
        dict(
            name=c["name"], hole=cells(c["hole"]), near=cells(c["near"]),
            start=int(first[c["start"]]), stop=int(first[c["stop"]]),
        )
        for c in courses
    ]  # fmt: skip
    error = 0.0
    for c, about in zip(courses, holes):
        real = World(flow, c["start"]).chance(c["hole"], c["stop"]).values
        page = rounded_chance(numbers[about["start"] : about["stop"]], top, c["hole"])
        error = max(error, float(abs(page - real).max()))
    if error > MOST_ERROR:
        raise ValueError(f"The page would give scores that are {error:.2%} wrong")
    km = abs(lat[1] - lat[0]) * 111
    days = times[0], times[-1]
    about = dict(
        shape=forcing.water.shape[1:], top=top.tolist(), times=times, courses=holes,
        lat=lat.round(4).tolist(), lon=lon.round(4).tolist(), error=error,
        name=" to ".join(f"{int(t[8:10])} {MONTHS[int(t[5:7]) - 1]} {t[:4]}" for t in days),
        cells=f"The cells are {km:.0f} km high, and the air has {len(forcing.layer)} layers.",
        coast=coastline(lon, lat),
    )  # fmt: skip
    changed = np.diff(numbers, axis=0, prepend=np.zeros_like(numbers[:1]))  # packs better
    packed = base64.b64encode(gzip.compress(changed.tobytes(), 9, mtime=0)).decode()
    page = Path(__file__).with_name("golf.html").read_text(encoding="utf-8")
    text = json.dumps(about, separators=(",", ":")).replace("<", "\\u003c")
    page = page.replace("/*about*/null", text).replace("/*packed*/", packed)
    Path(path).write_text(page, encoding="utf-8")
    return path


def coastline(lon, lat):
    """The land on the map, as rings in tenths of degrees. Natural Earth, public domain."""
    file = Path(__file__).with_name("golf_coast.json")
    rings = json.loads(file.read_text())["rings"] if file.exists() else []
    west, east = 10 * lon.min() - 20, 10 * lon.max() + 20
    south, north = 10 * lat.min() - 20, 10 * lat.max() + 20
    cut = [clip(np.reshape(r, (-1, 2)), west, south, east, north) for r in rings]
    return [ring.round().astype(int).ravel().tolist() for ring in cut if len(ring) > 2]


def clip(ring, west, south, east, north):
    """The part of a polygon inside a box, one side of the box at a time."""
    for axis, border, sign in ((0, west, 1), (0, east, -1), (1, south, 1), (1, north, -1)):
        inside = sign * (ring[:, axis] - border) >= 0
        new = []
        for a, b, a_in, b_in in zip(ring, np.roll(ring, -1, 0), inside, np.roll(inside, -1)):
            if a_in:
                new.append(a)
            if a_in != b_in:
                new.append(a + (b - a) * (border - a[axis]) / (b[axis] - a[axis]))
        ring = np.array(new)
        if not len(ring):
            break
    return ring


# The round that we ship: five holes in the real weather of early July 2021. I chose them for
# the wind: only the first and the fourth are what you would expect in a belt of west winds.
# name, box of the hole, km around it where you may not pour, first time, hours
ROUND = [
    ("Slovenia", [12, 44, 18, 48], 700, "2021-07-04", 48),
    ("The Tatras", [18, 48, 24, 52], 700, "2021-07-02", 48),
    ("Out at sea", [-30, 52, -24, 56], 700, "2021-07-02", 72),
    ("Bay of Biscay", [-12, 44, -6, 48], 700, "2021-07-05", 48),
    ("The long shot: Galicia", [-12, 42, -6, 46], 1700, "2021-07-04", 48),
]


def fewer_cells(forcing, n):
    """Blocks of n x n cells as one cell, with the mean by area."""
    weight = np.cos(np.deg2rad(forcing.latitude))
    block = dict(latitude=n, longitude=n, boundary="trim")
    total = weight.broadcast_like(forcing.rain.isel(time=0, drop=True)).coarsen(**block).sum()
    coarse = (forcing * weight).coarsen(**block).sum() / total
    coarse = coarse.transpose("time", "layer", "latitude", "longitude")
    for name in coarse.data_vars:
        coarse[name].attrs = forcing[name].attrs
    return coarse.assign_attrs(forcing.attrs)


def main(folder, path="rain-golf.html"):
    """Make the round of ROUND from the daily files with 0.25 degrees, 2 to 7 July 2021."""
    files = [next(Path(folder).glob(f"2021-07-{day:02}*.nc")) for day in range(2, 8)]
    days = [fewer_cells(open_forcing([file]), 4) for file in files]
    forcing = xr.concat(days, "time", data_vars="minimal").sel(time=slice(None, "2021-07-07T00"))
    make_round(forcing.assign_attrs(days[0].attrs), path)


def make_round(forcing, path):
    forcing = forcing.sel(latitude=slice(None, 34))  # Africa only makes the page larger
    flow = Flow(forcing, longest_step=3600, keep=True)
    courses = []
    for name, box, km, start, hours in ROUND:
        hole = region(box, forcing)
        first = int(np.flatnonzero(forcing.time.values == np.datetime64(start))[0])
        near = around(hole, km)
        courses.append(dict(name=name, hole=hole, near=near, start=first, stop=first + hours))
        chance = World(flow, first).chance(hole, first + hours).outside(near)
        print(f"{name}: {chance.at(chance.best()):.1%} from {chance.best()}")
    print(share(flow, courses, path), f"{Path(path).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
