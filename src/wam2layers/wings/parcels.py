"""A second opinion: follow parcels of water instead of the tagged part of each grid cell.

    from wam2layers.wings import parcels
    output = parcels.track(atmosphere, rain=tag)    # or a forcing; same output as wam.track

It asks the same question of the same data, but shares no code with moves.py and flow.py. Each
parcel is a bit of tagged water. It blows with the wind of its layer (or against it: rain goes
back), jumps to another layer now and then, and loses weight to evaporation, or rain. The core
mixes tagged water through a whole cell in each step, which smears it out. A parcel has a place
within the cell, so here nothing is smeared. Instead there is chance: another seed gives another
answer. The output says how much that matters.

What both methods share, by choice, are the assumptions: layers, `mixing`, rain from all layers
in proportion to their water, and "net" for water that comes or goes without a reason. So with
the same assumptions the difference is numerics; with others it is physics.

Within a cell and a step the wind changes linearly from side to side. Then the path is known
exactly (Pollock, 1988, Ground Water 26, 743-750).
"""

import hashlib
import inspect
from itertools import pairwise
from pathlib import Path

import numpy as np
import xarray as xr

RADIUS = 6.371e6  # of the earth, m
G = 9.80665  # m s-2
BATCHES = 20  # groups of parcels; the differences between them give the sampling error
FASTEST_MIXING = 1 / 300  # draughts exchange a layer at most once per 5 minutes: mixed enough
PLACES = {  # name: backward; forward
    "tagged": ("tagged rain", "tagged evaporation"),
    "found": ("evaporation that became tagged rain", "rain from tagged evaporation"),
    "edge": ("came in through the sides", "left through the sides"),
    "appeared": ("appears in the data without a reason", "always 0"),
    "vanished": ("tag left behind by water that vanished", "always 0"),
    "in_air": ("in the air at the start", "in the air at the end"),
}
WEST, EAST, NORTH, SOUTH, UP, DOWN, GROUND, REST = range(8)  # columns of Air.table


def track(data, rain=None, evaporation=None, number=200_000, seed=1, layers=2, mixing=3, step=1200):
    """Follow tagged rain back to its origin, or tagged evaporation to its fate.

    Arguments:
        data: an atmosphere on levels, or a forcing (then `layers` isn't used)
        rain or evaporation: the tag, 0 to 1, as for wam.track; one tag at a time
        number: of parcels. Four times more give half the sampling error
        seed: another number gives other chances
        layers: 2 for the layers of version 3, another number for equal parts of the surface
            pressure, or "levels" to give each level of the data its own layer
        mixing: as for wam.track: a number, or a function (water, net, seconds) -> kg. Or "air":
            no guess, but the vertical wind that follows from the mass of the air. Where it
            carries more water than the water balance says, something else (showers,
            turbulence) carried the difference back, so both happened
        step: seconds in which the weather is kept constant. Parcels may cross many cells in it

    Returns:
        the same dataset as wam.track, in kg m-2, plus `found_error`: the standard error of
        found by chance. The attribute sampling_error is the part of `found` that is misplaced
        by chance alone, to compare with wam.misplaced.
    """
    if (rain is None) == (evaporation is None):
        raise ValueError("Tag either rain (goes back) or evaporation (forward)")
    back = rain is not None
    weather = Weather(data, layers, mixing)
    order = range(len(weather.seconds))
    kind = "rain" if back else "evaporation"
    tag = xr.DataArray(rain if back else evaporation)
    if set(tag.dims) - {"time", "latitude", "longitude"}:
        raise ValueError("Parcels take one tag at a time")
    like = data[kind]
    xr.align(tag, like, join="exact")
    tag = tag.broadcast_like(like).transpose("time", "latitude", "longitude")

    # Each interval gets parcels in proportion to its tagged water, so all have the same weight
    source = np.zeros((len(order), *weather.shape[1:]))
    for i in order:
        part = tag.isel(time=i + 1).values
        if part.any():
            source[i] = part * weather.flat(kind, i + 1) * weather.seconds[i]  # kg
    if not source.sum() > 0:
        raise ValueError(f"There is no tagged {kind}")
    rng = np.random.default_rng(seed)
    weight = source.sum() / number
    ends = np.cumsum(source.reshape(len(order), -1).sum(1)[:: -1 if back else 1])
    ends = np.round(ends / weight).astype(int)

    size = source[0].size
    books = np.zeros((4, BATCHES, size))  # found, edge, appeared, vanished
    parcels = Parcels()
    for done, i in enumerate(reversed(order) if back else order):
        new = ends[done] - (ends[done - 1] if done else 0)
        amount = source[i].sum() / new if new else 0.0
        columns = systematic(source[i].ravel(), new, rng)
        born = rng.random(new)  # when in the interval, seen from the direction of tracking
        rng.shuffle(columns)
        parts = max(1, int(np.ceil(weather.seconds[i] / step)))
        for part in range(parts):
            middle = (part + 0.5) / parts
            air = weather.between(i, 1 - middle if back else middle, back)
            mine = (born * parts).astype(int) == part
            fresh = air.release(columns[mine], amount, rng)
            left = np.full(len(parcels.cell), weather.seconds[i] / parts)
            wait = (part + 1 - born[mine] * parts) / parts * weather.seconds[i]
            parcels = parcels.join(fresh)
            parcels = fly(parcels, np.concatenate([left, wait]), air, books, rng)

    in_air = np.bincount(parcels.cell, parcels.weight, size * weather.shape[0])
    return describe(data, weather, source.sum(0), books, in_air, back, {
        "number": number, "seed": seed, "step": step, "mixing": as_text(mixing),
        "parcel_layers": str(layers if "water" not in data else weather.shape[0]),
    })  # fmt: skip


def systematic(kg, number, rng):
    """Columns for so many parcels, as evenly as possible in proportion to their kg."""
    if not number:
        return np.zeros(0, int)
    ends = np.cumsum(kg)
    points = (np.arange(number) + rng.random()) / number * ends[-1]
    return np.minimum(np.searchsorted(ends, points, "right"), np.flatnonzero(kg)[-1])


class Parcels:
    """cell: number in the [layer, latitude, longitude] array; x, y: place in the cell, 0 to 1
    from west to east and from north to south; weight in kg."""

    def __init__(self, cell=(), x=(), y=(), weight=(), batch=()):
        self.cell, self.batch = np.asarray(cell, int), np.asarray(batch, int)
        self.x, self.y, self.weight = (np.asarray(a, float) for a in (x, y, weight))

    def join(self, other):
        return Parcels(*(np.concatenate([a, vars(other)[n]]) for n, a in self.arrays()))

    def pick(self, which):
        return Parcels(*(a[which] for _, a in self.arrays()))

    def arrays(self):
        return [(n, vars(self)[n]) for n in ("cell", "x", "y", "weight", "batch")]


class Air:
    """What a parcel in each cell experiences, in the direction of tracking, per second.

    table: [cell, 8]: speed at the west, east, north and south side, in cells per second
        (positive to the east and south); the chance to jump to the layer above, or below; the
        part of its weight that goes to the ground (backward: evaporation), and to `rest` (what
        the data can't explain; negative if the parcel gets heavier)
    share: the part of the water of each column in and below each layer, to choose a layer
    """

    def __init__(self, table, share, shape, wraps, back):
        self.table, self.share, self.shape, self.wraps = table, share, shape, wraps
        self.back = back

    def release(self, columns, weight, rng):
        """New parcels: rain comes from all layers; evaporation starts in the lowest."""
        n = len(columns)
        layer = np.zeros(n, int)
        if self.back:
            layer = (rng.random(n) > self.share[:, columns]).sum(0)
        cell = layer * self.share.shape[1] + columns
        batch = rng.integers(0, BATCHES, n)
        return Parcels(cell, rng.random(n), rng.random(n), np.full(n, weight), batch)


def fly(parcels, left, air, books, rng):
    """Move each parcel for `left` seconds; return those that are still in the domain."""
    p, (_, rows, columns) = parcels, air.shape
    size = rows * columns
    luck = rng.exponential(size=len(p.cell))  # a jump follows when this is used up
    active, out = np.arange(len(p.cell)), np.zeros(len(p.cell), bool)
    for _ in range(100_000):
        if not len(active):
            return p.pick(~out)
        cell, x, y, rest = p.cell[active], p.x[active], p.y[active], left[active]
        now = air.table[cell]
        to_x, speed_x = time_to_side(x, now[:, WEST], now[:, EAST])
        to_y, speed_y = time_to_side(y, now[:, NORTH], now[:, SOUTH])
        jumps = now[:, UP] + now[:, DOWN]
        with np.errstate(divide="ignore", invalid="ignore"):
            to_jump = np.where(jumps > 0, luck[active] / jumps, np.inf)
        t = np.minimum(np.minimum(to_x, to_y), np.minimum(to_jump, rest))
        x = path(x, now[:, WEST], now[:, EAST], t)
        y = path(y, now[:, NORTH], now[:, SOUTH], t)

        # Weight: evaporation takes, and the rest takes or gives, all the way
        old, rate = p.weight[active], now[:, GROUND] + now[:, REST]
        change = -np.expm1(-rate * t)
        spent = old * np.where(rate != 0, change / np.where(rate != 0, rate, 1), t)
        p.weight[active] = old * (1 - change)
        where = p.batch[active] * size + cell % size
        for book, kg in (
            (0, now[:, GROUND]), (2, np.maximum(now[:, REST], 0)), (3, np.maximum(-now[:, REST], 0)),
        ):  # fmt: skip
            add(books[book], where, kg * spent)

        # What ended this stretch: a side, a jump, or the end of the time
        side_x = to_x <= t
        side_y = (to_y <= t) & ~side_x
        jump = (to_jump <= t) & ~side_x & ~side_y
        luck[active] -= t * jumps
        go_east, go_south = speed_x > 0, speed_y > 0
        row, column = cell // columns % rows, cell % columns
        new_column = column + np.where(side_x, np.where(go_east, 1, -1), 0)
        new_row = row + np.where(side_y, np.where(go_south, 1, -1), 0)
        if air.wraps:
            new_column %= columns
        x = np.where(side_x, np.where(go_east, 0.0, 1.0), x)
        y = np.where(side_y, np.where(go_south, 0.0, 1.0), y)
        gone = (new_column < 0) | (new_column >= columns) | (new_row < 0) | (new_row >= rows)
        up = rng.random(len(active)) * jumps < now[:, UP]
        layer = cell // size + np.where(jump, np.where(up, 1, -1), 0)
        luck[active[jump]] = rng.exponential(size=jump.sum())
        add(books[1], where[gone], p.weight[active][gone])
        out[active[gone]] = True
        p.x[active], p.y[active], left[active] = x, y, rest - t
        p.cell[active] = np.where(gone, cell, (layer * rows + new_row) * columns + new_column)
        active = active[~gone & (rest - t > 0)]
    raise RuntimeError("Parcels keep jumping: the layers are too thin for this mixing")


def add(book, where, kg):
    book += np.bincount(where, kg, book.size).reshape(book.shape)


def time_to_side(x, low, high):
    """When a parcel at x (0 to 1) reaches a side, and its speed now.

    low, high: the speed at x = 0 and x = 1; in between it changes linearly.
    """
    slope = high - low
    speed = low + slope * x
    ahead, distance = np.where(speed > 0, high, low), np.where(speed > 0, 1 - x, -x)
    with np.errstate(divide="ignore", invalid="ignore"):
        bend = slope * distance / speed  # relative change of the speed until the side
        t = distance / speed * np.where(abs(bend) > 1e-9, np.log1p(bend) / bend, 1)
    return np.where(ahead * speed > 0, t, np.inf), speed  # else it never gets there


def path(x, low, high, t):
    """The place after t seconds."""
    slope = high - low
    bend = slope * t
    stretch = np.where(abs(bend) > 1e-9, np.expm1(bend) / np.where(bend != 0, bend, 1), 1)
    return np.clip(x + (low + slope * x) * t * stretch, 0, 1)


class Weather:
    """Reads the data one time at a time, and works out what happens between two times."""

    def __init__(self, data, layers, mixing):
        self.data, self.layers, self.mixing = data, layers, mixing
        gaps = np.diff(data.time.values)
        self.seconds = np.array(
            [
                g.total_seconds() if hasattr(g, "total_seconds") else g / np.timedelta64(1, "s")
                for g in gaps
            ]
        )
        lat, lon = (np.radians(data[n].values.astype(float)) for n in ("latitude", "longitude"))
        d_lon = (lon[-1] - lon[0]) / (len(lon) - 1)
        half = np.diff(lat) / 2 if len(lat) > 1 else np.array([-d_lon / 2])
        sides = np.r_[lat[0] - half[0], lat[:-1] + half[: len(lat) - 1], lat[-1] + half[-1]]
        sides = np.clip(sides, -np.pi / 2, np.pi / 2)
        self.height = RADIUS * (sides[:-1] - sides[1:])[:, None]  # m, of each row
        self.width = RADIUS * d_lon * np.cos(sides)[:, None]  # m, of the sides between the rows
        self.area = RADIUS**2 * d_lon * (np.sin(sides[:-1]) - np.sin(sides[1:]))[:, None]
        self.wraps = bool(np.isclose(d_lon * len(lon), 2 * np.pi, rtol=1e-3))
        self.kept = {}
        self.shape = self.at(0)[0][0].shape

    def flat(self, name, i):
        """Rain or evaporation in kg/s, the mean of the interval before time i."""
        field = self.data[name].isel(time=i).transpose("latitude", "longitude")
        return field.values.astype(float) * self.area

    def at(self, i):
        """At time i, for the water, and also for the air if the mixing needs it: kg in each
        cell, and kg/s through all west and east, and all north and south sides."""
        if i not in self.kept:
            now = self.data.isel(time=i)
            if "water" not in now:
                now = add_up(now, self.layers, self.mixing == "air")
            elif self.mixing == "air" and "air" not in now:
                raise ValueError("Mixing by the air needs an atmosphere, or parcels.layered")
            names = [("water", "east", "north"), ("air", "air_east", "air_north")]
            self.kept = {k: v for k, v in self.kept.items() if abs(k - i) == 1}
            self.kept[i] = [
                self.through_sides(*(now[n].transpose("layer", ...).values for n in three))
                for three in names[: 2 if self.mixing == "air" else 1]
            ]
        return self.kept[i]

    def through_sides(self, kg, east, north):
        """The wind at a side is the mean of its two cells; at an outer side, that of one cell."""
        kg, east, north = (a.astype(float) for a in (kg, east, north))
        x = np.pad(east, [(0, 0), (0, 0), (1, 1)], mode="wrap" if self.wraps else "edge")
        y = np.pad(north, [(0, 0), (1, 1), (0, 0)], mode="edge")
        x = (x[..., :-1] + x[..., 1:]) / 2 * self.height
        y = -(y[:, :-1] + y[:, 1:]) / 2 * self.width
        return kg * self.area, x, y

    def between(self, i, part, back):
        """The air at a moment between the times i and i + 1 (part: 0 to 1)."""
        old, new = self.at(i), self.at(i + 1)
        rates = [(b[0] - a[0]) / self.seconds[i] for a, b in zip(old, new)]
        now = [[a + (b - a) * part for a, b in zip(*pair)] for pair in zip(old, new)]
        water, x, y = now[0]
        rain, evaporation = (self.flat(n, i + 1) for n in ("rain", "evaporation"))
        column = water.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(column > 0, water / column, 1 / len(water))
        source = -rain * share
        source[0] += evaporation
        down, rest = closure(rates[0], x, y, source, share)
        if self.mixing == "air":
            air, *winds = now[1]
            wind, _ = closure(rates[1], *winds, 0, air / air.sum(0))
            wind *= np.where(wind > 0, (water / air)[1:], (water / air)[:-1])  # kg of water
            other = down - wind  # what the resolved wind doesn't explain: showers, turbulence
            draught = np.maximum(wind, 0) + np.maximum(other, 0) - np.maximum(down, 0)
        elif callable(self.mixing):
            through_top = np.concatenate([down, 0 * column[None]])
            draught = np.asarray(self.mixing(water, through_top, 1.0), float)[:-1]
        else:
            draught = self.mixing * abs(down)
        draught = np.minimum(draught, FASTEST_MIXING * np.minimum(water[:-1], water[1:]))
        up, down = np.maximum(-down, 0) + draught, np.maximum(down, 0) + draught

        none = np.zeros((1, *column.shape))
        if back:  # to where the water came from
            x, y, up, down = -x, -y, down, up
            ground = np.concatenate([evaporation[None], np.repeat(none, len(water) - 1, 0)])
        else:  # "net": water that vanishes leaves its tag behind, so parcels don't notice
            ground, rest = rain * share, 0 * rest
        table = [x[..., :-1], x[..., 1:], y[:, :-1], y[:, 1:]]
        table += [np.concatenate([up, none]), np.concatenate([none, down]), ground, rest]
        per_kg = np.divide(1, water, out=np.zeros_like(water), where=water > 0)
        table = np.stack([a * per_kg for a in table], -1).reshape(-1, len(table))
        share = np.cumsum(share, 0).reshape(len(share), -1)
        share[-1] = 1
        return Air(table, share, self.shape, self.wraps, back)


def closure(rate, x, y, source, share):
    """What the balance of each layer says about the exchange between them, in kg/s.

    Returns the net flux down through the borders between the layers, and what is left in
    each layer. A whole column that doesn't close has no known reason; that part is divided
    over the layers by `share`. All other changes must come from the layers above or below.
    """
    gain = rate - (x[..., :-1] - x[..., 1:] + y[:, :-1] - y[:, 1:]) - source
    rest = gain.sum(0) * share
    # Nothing comes through the top, so what the layers above a border lose passes it
    return -np.cumsum((gain - rest)[::-1], axis=0)[::-1][1:], rest


def add_up(now, layers, air=False):
    """Water (kg m-2) and its fluxes in layers, at one time, from the air on levels; the ground
    first. air: also those of the air itself."""
    now = now.transpose("level", "latitude", "longitude", ...)
    q, u, v, top, bottom = (
        now[n].values.astype(float) for n in ("q", "u", "v", "p_top", "p_bottom")
    )
    ps = now.ps.values.astype(float)
    if layers == "levels":  # from the ground up; the level bounds follow the surface pressure
        order = np.argsort(-bottom.mean((1, 2)))
        parts = [(np.arange(len(q)) == k)[:, None, None] * 1.0 for k in order]
    else:  # 2 as version 3: a border at about 800 hPa at sea level
        borders = [ps * part for part in np.linspace(1, 0, layers + 1)]
        if layers == 2:
            borders[1] = 0.72878581 * ps + 7438.803
        parts = []
        for low, high in pairwise(borders):
            inside = (np.minimum(bottom, low) - np.maximum(top, high)).clip(0)
            parts.append(np.divide(inside, bottom - top, out=0 * q, where=bottom > top))
    mass = np.maximum(bottom - top, 0) / G
    names = {"water": q * mass, "east": q * mass * u, "north": q * mass * v}
    if air:
        names |= {"air": mass, "air_east": mass * u, "air_north": mass * v}
    dims = ("layer", "latitude", "longitude")
    return xr.Dataset(
        {n: (dims, np.stack([(a * p).sum(0) for p in parts])) for n, a in names.items()}
    )


def layered(atmosphere, layers=8):
    """The layers that `track` would make, with the air: to save memory in a long run."""
    times = [
        add_up(atmosphere.isel(time=i), layers, True).astype("float32")
        for i in range(atmosphere.sizes["time"])
    ]
    data = xr.concat(times, atmosphere.time).assign_coords(
        latitude=atmosphere.latitude, longitude=atmosphere.longitude
    )
    data = data.assign({n: atmosphere[n] for n in ("rain", "evaporation")})
    return data.drop_vars("level", errors="ignore").assign_attrs(atmosphere.attrs)


def mixing_by_air(data, layers=2, skip=1):
    """The `mixing` that carries as much water as the vertical wind does, at each border.

    That is the draughts of mixing="air" as a multiple of the net exchange, both added up over
    all cells and every `skip`th interval. Draughts that the wind on the grid doesn't show, such as
    showers and turbulence, are not in it, unless they work against the wind.
    """
    air, still = Weather(data, layers, "air"), Weather(data, layers, 0)
    draughts = net = 0
    for i in range(0, len(air.seconds), skip):
        water = (still.at(i)[0][0] + still.at(i + 1)[0][0]) / 2
        carried = []
        for weather in (air, still):
            table = weather.between(i, 0.5, back=False).table.reshape(*water.shape, -1)
            carried.append((table[1:, ..., DOWN] * water[1:], table[:-1, ..., UP] * water[:-1]))
        (down, up), (net_down, net_up) = carried
        draughts = draughts + (down - net_down + up - net_up).sum((1, 2)) / 2
        net = net + (net_down + net_up).sum((1, 2))
    return draughts / net


def describe(data, weather, tagged, books, in_air, back, settings):
    """The output dataset, with the names of the core."""
    grid, area = ("latitude", "longitude"), weather.area * np.ones(weather.shape[1:])
    kg = dict(tagged=tagged, in_air=in_air.reshape(weather.shape))
    for name, book in zip(("found", "edge", "appeared", "vanished"), books):
        kg[name] = book.sum(0).reshape(area.shape)
    error = np.sqrt(BATCHES * books[0].var(0, ddof=1))  # of the sum of the batches
    output = xr.Dataset(coords={n: data[n] for n in grid})
    for name, words in PLACES.items():
        about = dict(units="kg m-2", long_name=name.replace("_", " "))
        about["description"] = "Tagged water: " + words[0 if back else 1]
        output[name] = (("layer", *grid) if name == "in_air" else grid, kg[name] / area, about)
    about = dict(units="kg m-2", long_name="standard error of found, by chance")
    output["found_error"] = (grid, error.reshape(area.shape) / area, about)
    about = dict(units="m2", long_name="area of the cell")
    output = output.assign_coords(area=(grid, area, about))
    # A normal error is sqrt(2 / pi) of its standard error on average; "misplaced" halves it
    chance = np.sqrt(2 / np.pi) * error.sum() / books[0].sum() / 2 if books[0].any() else np.nan
    output.attrs = {k: v for k, v in data.attrs.items()} | settings | {
        "title": "Tagged water, followed as parcels by WAM2layers",
        "direction": "backward" if back else "forward", "engine": "parcels",
        "first_time": str(data.time.values[0]), "last_time": str(data.time.values[-1]),
        "sampling_error": float(chance),
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12],
    }  # fmt: skip
    return output


def as_text(mixing):
    if callable(mixing):
        return inspect.getsource(mixing)
    return mixing if mixing == "air" else str(float(mixing))
