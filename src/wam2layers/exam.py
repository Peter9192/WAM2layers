"""Known answers in made-up weather, and the same with one line of the model broken.

`exam()` takes a few seconds. `exam(mistakes=True)` also repeats all known answers for each
line in MISTAKES: a check that never fails proves nothing. A new line in the physics or the
reader needs a mistake here that some known answer notices.
"""

import sys
import tempfile
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from itertools import pairwise
from pathlib import Path
from shutil import copytree, ignore_patterns

import numpy as np
import xarray as xr

METRES = np.pi / 180 * 6.371e6  # per degree of latitude


@dataclass
class Check:
    name: str
    passes: bool
    message: str = ""
    notices: list = field(default_factory=list)  # names of mistakes


@dataclass
class Mistake:
    name: str
    file: str
    right: str
    wrong: str


MISTAKES = [Mistake(*line) for line in [
    ('on and back swapped', 'moves', 'on, back = np.maximum(rest, 0), np.maximum(-rest, 0)', 'on, back = np.maximum(-rest, 0), np.maximum(rest, 0)'),
    ('no wind back', 'moves', 'real_back = back *', 'real_back = 0 * back *'),
    ('rain halved', 'moves', 'rains = held *', 'rains = held / 2 *'),
    ('rain from the lowest layer', 'moves', 'rains = held * ratio(rain, column)', 'rains = np.zeros_like(before)\n    rains[0] = rain'),
    ('rain by the water at the start', 'moves', 'held = np.minimum(before, after)', 'held = before * 1.0'),
    ('evaporation on top', 'moves', 'evaporates[0] = evaporation', 'evaporates[-1] = evaporation'),
    ('evaporation halved', 'moves', 'evaporates[0] = evaporation', 'evaporates[0] = evaporation / 2'),
    ('exchange ignores what blows out', 'moves', 'need = after - before - (into + evaporates - out', 'need = after - before - (into + evaporates + out'),
    ('middle layers mix too little', 'moves', 'room[1:-1] /= 2', 'room[1:-1] /= 3'),
    ('flux of the wrong neighbour, east', 'flow', 'east[..., :-1]) / 2', 'east[..., :1]) / 2'),
    ('flux of the wrong neighbour, south', 'flow', 'north[:, :-1]) / 2', 'north[:, :1]) / 2'),
    ('no wind limit', 'moves', 'if (out > give).any() or (into > take).any():', 'if False:'),
    ('limit on giving only', 'moves', 'real_on = on * np.minimum(may_give, next_takes)', 'real_on = on * may_give'),
    ('held back not reported', 'moves', 'held_back=held_back', 'held_back=0.0'),
    ('west and north edge not booked', 'moves', 'edge_out[start] += np.maximum(-first, 0) * may_give[start]', 'pass'),
    ('inflow from west and north not booked', 'moves', 'edge_in[start] += np.maximum(first, 0) * may_take[start]', 'pass'),
    ('exchange turned', 'moves', 'up, down = np.maximum(-net, 0), np.maximum(net, 0)', 'up, down = np.maximum(net, 0), np.maximum(-net, 0)'),
    ('no limit on the exchange', 'moves', 'net = np.clip(net, -room, room)', 'room = np.maximum(room, abs(net))'),
    ('rest of a column left where it is', 'moves', 'need -= mean * ratio(need.sum(0), mean.sum(0))', 'need -= 0 * mean'),
    ('rest of a column spread evenly', 'moves', 'need -= mean * ratio(need.sum(0), mean.sum(0))', 'need -= need.mean(0)'),
    ('no mixing', 'moves', 'else mixing * abs(net)', 'else 0 * net'),
    ('no limit on mixing', 'moves', 'swap = np.minimum(swap, np.minimum(mixed, room - abs(net)))', 'swap = swap * 1'),
    ('draughts swap whole layers', 'moves', 'np.minimum(mixed, room - abs(net))', 'room - abs(net)'),
    ('middle layers mix twice', 'moves', 'room[1:-1] /= 2', 'room[1:-1] /= 1'),
    ('unexplained hidden', 'moves', 'appeared=np.maximum(rest, 0),', 'appeared=0 * rest,'),
    ('vanished water takes its tag', 'moves', 'carry(moves, ratio(kg, moves.kept[..., None]), tag)', 'carry(moves, ratio(kg, moves.before[..., None]), tag)'),
    ('backward: wrong water', 'moves', 'earlier = ratio(cells, moves.kept[..., None])', 'earlier = ratio(cells, moves.after[..., None])'),
    ('backward: rain not swapped', 'moves', 'rain=self.evaporation,', 'rain=self.rain,'),
    ('backward: vanished not booked', 'moves', 'books["vanished"] +=', 'books["edge"] += 0 *'),
    ('edge booked in another row', 'moves', '-change["edge"].sum(0)', '-np.roll(change["edge"].sum(0), 1, 0)'),
    ('edge lost', 'moves', 'result["edge"] = -moves.edge_out', 'result["edge"] = -0 * moves.edge_out'),
    ('exchange by the water at the start', 'moves', 'mean = (before + after) / 2', 'mean = before * 1.0'),
    ('joined, and also open at the edge', 'moves', 'if axis == SOUTH or not wraps:', 'if True:'),
    ('north-south joined', 'moves', 'if axis == SOUTH or not wraps:', 'if axis == EAST and not wraps:'),
    ('appeared not booked', 'moves', 'books["appeared"] += (moves.appeared[..., None] * chance).sum(0)', 'pass'),
    ('mixing function ignored', 'moves', 'mixing(mean, net, seconds) if callable(mixing) else mixing * abs(net)', '(3 if callable(mixing) else mixing) * abs(net)'),
    ('mixing function gets the net without limit', 'moves', 'mixing(mean, net, seconds) if callable(mixing)', 'mixing(mean, 2 * net, seconds) if callable(mixing)'),
    ('rain from an empty column lost', 'moves', ' or (rain[column <= 0] > 0).any()', ''),
    ('south wind turned', 'flow', 'south = -(north[:, 1:]', 'south = (north[:, 1:]'),
    ('south wind halved', 'flow', 'north[:, :-1]) / 2', 'north[:, :-1]) / 4'),
    ('east wind halved', 'flow', 'east[..., :-1]) / 2', 'east[..., :-1]) / 4'),
    ('side measured at the wrong latitude', 'flow', 'np.cos(sides)', 'np.cos(np.append(sides[1:], sides[-1]))'),
    ('no wind through the north and south edge', 'flow', '(1, 1), (0, 0)], mode="edge"', '(1, 1), (0, 0)]'),
    ('no wind through the east and west edge', 'flow', '(0, 0), (1, 1)], mode="edge"', '(0, 0), (1, 1)]'),
    ('cell area ignored', 'flow', 'self.forcing[n].values[i + 1].astype(float) * self.area', 'self.forcing[n].values[i + 1].astype(float) * self.area.mean()'),
    ('rain of the hour before', 'flow', 'self.forcing[n].values[i + 1]', 'self.forcing[n].values[i]'),
    ('tag of the wrong hour', 'flow', 'tag[i + 1]', 'tag[i]'),
    ('no short steps', 'flow', 'if step.held_back and not last:', 'if False:'),
    ('winds of the hour in reverse', 'flow', '(a + (b - a) * middle)', '(b + (a - b) * middle)'),
    ('wind of the start of the hour', 'flow', '(j + 0.5) / parts', '0'),
    ('east and west not joined', 'flow', 'self.wraps = bool(', 'self.wraps = 0 * bool('),
    ('backward: first step first', 'flow', 'reversed(steps) if back else steps', 'steps'),
    ('in the air at the wrong end', 'flow', 'end = 0 if back else n', 'end = n'),
    ('water jumps in the last step', 'flow', '(j + 1) / parts', '(j + 0.9) / parts'),
    ('poles not cut off', 'flow', 'sides.clip(-90, 90)', 'sides'),
    ('held back not in the output', 'flow', 'max(self.held_back.values())', '0.0'),
    ('air not weighted by area', 'flow', 'many))) * area', 'many))) * area.mean()'),
    ('air of the end not booked', 'flow', 'books["tagged"][-1 if back else 0] += air.sum(0)', 'pass'),
    ('alarm without sign', 'flow', '(s.appeared - s.vanished)', '(s.appeared + s.vanished)'),
    ('alarm adds up nothing', 'flow', 'abs(sum(self._rest[i] for i in range(k, k + size))).sum()', 'abs(self._rest[k]).sum()'),
    ('steps too long', 'flow', 'int(np.ceil(', 'int(np.floor('),
    ('periods one off', 'flow', 'np.searchsorted(last.values, order)', "np.searchsorted(last.values, order, side='right').clip(max=len(last) - 1)"),
    ('cells on their side', 'flow', 'np.deg2rad(dlon)\n', 'np.deg2rad(dlat.mean())\n'),
    ('humidity factor', 'atmosphere', '611.21', '622.21'),
    ('dew forgotten', 'atmosphere', 'rain=air.rain + air.dew', 'rain=air.rain'),
    ('rain around its label', 'atmosphere', 'np.array([end[0] - (end[1] - end[0]), *end[:-1]])', 'end - (end[1] - end[0]) / 2'),
    ('latitudes not turned', 'atmosphere', '.sortby("latitude", ascending=False)', ''),
    ('total water ignored', 'atmosphere', 'water * air.total / water.sum("level")', 'water'),
    ('negative water thrown away', 'atmosphere', 'values[:, k + 1] += lack', 'pass'),
    ('amount per hour, not per interval', 'atmosphere', 'factor / intervals(values.time).min()', 'factor / 3600'),
    ('levels up to the next one', 'atmosphere', 'bottom = (p + below) / 2', 'bottom = below'),
    ('air below the ground counts', 'atmosphere', 'p_bottom=bottom.where(above, ps)', 'p_bottom=bottom'),
    ('longitudes not turned', 'atmosphere', '(data.longitude + 180) % 360 - 180', 'data.longitude'),
    ('bounds ignored', 'atmosphere', 'if "begin" in rate.coords:', 'if False:'),
    ('dew after the mean', 'atmosphere', 'over_intervals(-evaporation.clip(max=0), times', 'over_intervals(evaporation * 0, times'),
    ('no top of the atmosphere', 'atmosphere', 'fillna(p[0] / 2)', 'fillna(p[0])'),
    ('heat of ice', 'atmosphere', 'LATENT_HEAT = 2.45e6', 'LATENT_HEAT = 2.83e6'),
    ('size not checked', 'atmosphere', 'if problem and name not in trust:', 'if False:'),
    ('order of the layers', 'forcing', 'for low, high in pairwise(borders)', 'for low, high in list(pairwise(borders))[::-1]'),
    ('border of the layers', 'forcing', '0.72878581 * ps + 7438.803', '0.72878581 * ps'),
    ('east and north swapped', 'forcing', '("east", atmosphere.u)', '("east", atmosphere.v)'),
    ('levels not split at a border', 'forcing', 'np.maximum(atmosphere.p_top, high)', 'atmosphere.p_top'),
    ('equal layers wrong', 'forcing', 'ps * (1 - k / layers)', 'ps * (1 - k / (layers + 1))'),
    ('version 3: north and east swapped', 'forcing', '"east": "fx", "north": "fy"', '"east": "fy", "north": "fx"'),
    ('version 3: layers swapped', 'forcing', '(f"{old}_lower", f"{old}_upper")', '(f"{old}_upper", f"{old}_lower")'),
    ('negative rain accepted', 'forcing', 'values.min() < 0', 'False'),
]]  # fmt: skip


def exam(mistakes=False):
    """Check all known answers; with mistakes, also which check notices which mistake.

    mistakes: True for all of MISTAKES, or a list with some of them.
    """
    checks = {name: Check(name, not bad, bad) for name, bad in failures(copy()).items()}
    for mistake in MISTAKES if mistakes is True else mistakes or []:
        for name, bad in failures(copy(mistake)).items():
            if bad:
                checks[name].notices.append(mistake.name)
    return list(checks.values())


def copy(*mistakes):
    """The package once more, under another name, with some lines changed.

    That is why the core imports its own files with a dot.
    """
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder) / "copy"
        copytree(Path(__file__).parent, folder, ignore=ignore_patterns("wings", "_*_"))
        for mistake in mistakes:
            file = folder / f"{mistake.file}.py"
            text = file.read_text()
            if text.count(mistake.right) != 1:
                raise ValueError(f"Repair the exam: {mistake.right!r} isn't once in {file}")
            file.write_text(text.replace(mistake.right, mistake.wrong))
        name = "wam2layers_copy"
        spec = spec_from_file_location(name, folder / "__init__.py")
        module = sys.modules[name] = module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        finally:
            for n in [n for n in sys.modules if n.startswith(name)]:
                del sys.modules[n]
    return module


def failures(wam, cases=None):
    result = {}
    for case in cases or CASES:
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                case(wam)
            result[case.__name__] = ""
        except (AssertionError, ValueError, ArithmeticError, LookupError) as error:
            result[case.__name__] = f"{type(error).__name__}: {error}"[:200]
    return result


def close(got, expected, within=1e-9):
    got, expected = np.asarray(got, float), np.asarray(expected, float)
    wrong = abs(got - expected).max() / max(abs(expected).max(), 1e-300)
    assert wrong <= within, f"{got.ravel()[:4]} instead of {expected.ravel()[:4]}"


def refused(function, *args, word="", **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as error:
        assert word in str(error), f"the message doesn't name {word}: {error}"
    else:
        raise AssertionError("wrong data were accepted")


def step(function, moves, state, tag):
    books = defaultdict(float)
    return function(moves, state, tag, books), books


def still(wam, before, after, rain=0.0, evaporation=0.0, mixing=3):
    """The moves in one cell without wind, from numbers per layer."""
    before, after = (np.array(x, float).reshape(-1, 1, 1) for x in (before, after))
    n = len(before)
    winds = np.zeros((n, 1, 2)), np.zeros((n, 2, 1))
    ground = np.full((1, 1), rain), np.full((1, 1), evaporation)
    return wam.make_moves(before, after, *winds, *ground, mixing)


# The known answers. Each takes the package, or a broken copy of it.


def paper(wam):
    """8 kg; a quarter moves on per step, in four directions: 4.5, 3, 0.5."""
    for axis, sign in ((1, 1), (1, -1), (2, 1), (2, -1)):
        water, none = np.full((1, 9, 9), 8.0), np.zeros((9, 9))
        east, south = np.zeros((1, 9, 10)), np.zeros((1, 10, 9))
        (south if axis == 1 else east)[:] = 2 * sign
        moves = wam.make_moves(water, water, east, south, none, none)
        kg = np.zeros((1, 9, 9, 1))
        kg[0, 4, 4] = 8
        for _ in range(2):
            kg, _books = step(wam.moves.forward, moves, kg, none[..., None])
        row = np.moveaxis(kg[0, ..., 0], axis - 1, 0)[::sign, 4]
        close(row[4:7], [4.5, 3, 0.5])


def column(wam):
    """Still air: evaporation below, rain from both layers, exchange and mixing."""
    for mixing, more in ((3, 1.5), (lambda water, net, seconds: water * abs(net) / 2, 2.5)):
        moves = still(wam, [10, 10], [10, 10], rain=1, evaporation=1, mixing=mixing)
        kg, low, high, rain, fell = np.zeros((2, 1, 1, 1)), 0, 0, 0, 0
        for _ in range(20):
            kg, books = step(wam.moves.forward, moves, kg, np.ones((1, 1, 1)))
            rain += books["found"].sum()
            up, down = low * (0.5 + more) / 10, high * more / 10  # 0.5 goes up
            fell += (low + high) * 0.05
            low, high = low * 0.95 - up + down + 1, high * 0.95 + up - down
        close([*kg.ravel(), rain], [low, high, fell])


def leftover(wam):
    """A column that loses 3 kg without reason: by the water of the layers, 7 to 4."""
    moves = still(wam, [12, 6], [9, 6])  # on average 10.5 and 6
    close(moves.vanished.ravel(), [3 * 7 / 11, 3 * 4 / 11])
    close(moves.between["exchange"][1].ravel(), [3 * 4 / 11, 0])  # up, for the upper one
    close(still(wam, [12, 6], [9, 6], rain=1).rain.ravel(), [0.6, 0.4])  # as 9 to 6
    refused(still, wam, [0], [0], rain=1)
    refused(still, wam, [1, 10], [1, 1], rain=4)  # 2 kg from each layer
    refused(still, wam, [10, 10], [1, 10], evaporation=2)
    # At most completely mixed: a * b / (a + b). The layer in the middle gives half to each side.
    moves = still(wam, [10, 10, 10], [10, 10, 10], rain=1, evaporation=1, mixing=1000)
    half = (10 - 1 / 3) / 2  # below it 9 is free: 10 - 1 of evaporation; above it 2 * half
    close(moves.between["mixing"][1].ravel(), [9 * half / (9 + half), 2 * half / 3, 0])


def leak(wam):
    """1 kg per step appears in 10 kg: rain after four steps is 4/14 unexplained."""
    chance, total = np.zeros((1, 1, 1, 1)), defaultdict(float)
    for k in (4, 3, 2, 1, 0):
        moves = still(wam, [10 + k], [11 + k], rain=k == 4)
        chance, books = step(wam.moves.backward, moves, chance, np.ones((1, 1, 1)))
        for name, kg in books.items():
            total[name] += kg.sum()
    close([total["appeared"] - total["vanished"], 10 * chance.sum()], [4 / 14, 10 / 14])


def lift(wam):
    """The wind brings 2 kg to a cell below, and takes 2 kg from the one above it."""
    water, none = np.full((2, 1, 3), 10.0), np.zeros((1, 3))
    east = np.reshape([[1.0, 1, -1, -1], [-1, -1, 1, 1]], (2, 1, 4))
    moves = wam.make_moves(water, water, east, np.zeros((2, 2, 3)), none, none)
    _, up, down = moves.between["exchange"]
    close(up[0, 0], [0, 2, 0])
    close([down, moves.appeared, moves.vanished], np.zeros((3, 2, 1, 3)))


def strong_wind(wam):
    """A wind that asks three times the water of each cell: two thirds are held back."""
    water, none = np.full((1, 3, 5), 8.0), np.zeros((3, 5))
    winds = np.full((1, 3, 6), 24.0), np.zeros((1, 4, 5))
    close(wam.make_moves(water, water, *winds, none, none).held_back, 2 / 3)
    # Only the middle cell is short of water, and all have room: 16 of 6 * 24 kg is held.
    water[..., [0, 1, 3, 4]] = 80
    close(wam.make_moves(water, 30 * water, *winds, none, none).held_back, 1 / 9)
    weather = wam.made_up(1, east=16 * 3 * METRES / 3600)  # also in 16 short steps
    close(wam.track(weather, rain=0, longest_step=3600).held_back, 2 / 3, 1e-4)


def puff(wam):
    """Water goes as far as the wind blows, also when that is more than a cell per hour."""
    lat, lon, hour = np.arange(56, 43.9, -0.5), np.arange(0, 30.1, 0.5), np.arange(13.0)
    hour = hour[:, None, None]
    tag = xr.DataArray(np.zeros((25, 61)), dims=("latitude", "longitude"))
    tag[12, 30] = 1
    # The wind grows to full strength in 12 hours. The puff rises during the first hour.
    far = np.mean([(12**2 - s**2) / 2 / 12 for s in np.linspace(0, 1, 101)]) * 3600
    for east, north in ((0, 20), (20, 0), (0, -20), (-20, 0)):
        wind = [(x * hour / 12)[:, None] for x in (east, north)]
        weather = wam.made_up(12, lat, lon, 20, *wind, evaporation=1e-5 * (hour == 1))
        flow = wam.Flow(weather, longest_step=3600)
        output = flow.track(evaporation=tag)
        kg = (output.in_air[0] * output.area).values
        assert len(flow.moves(11)) > 1, "no shorter steps"
        close(kg.sum() + wam.budget(output).edge, 1e-5 * 3600 * flow.area[12, 0])
        up = (kg * lat[:, None]).sum() / kg.sum() - 50
        right = (kg * (lon - 15)).sum(1) @ np.cos(np.deg2rad(lat)) / kg.sum()
        close([up, right], np.array([north, east]) * far / METRES, 0.015)


def alarm(wam):
    """Rain without evaporation adds up over 12 hours; water that comes and goes doesn't."""
    water = 20 + np.arange(25)[:, None, None, None] % 2
    weather = wam.made_up(24, water=water, rain=1e-4)
    close(wam.Flow(weather).unexplained_weather(), 1e-4 * 12 * 3600 / 20, 1e-6)


def outer_sides(wam):
    """What a steady wind takes over each of the four sides in an hour, in and out."""
    lat, lon = np.arange(60, 49, -2.0), np.arange(8.0)
    high, middle, low = METRES * np.cos(np.deg2rad([61, 55, 49]))  # m, sides to the north or south
    water = np.reshape([15, 5, 16, 5], (2, 2, 1, 1))  # it grows, so that nothing vanishes
    west, east = np.zeros((2, 6, 8))  # the length of the outer sides, in the cells that have them
    west[:, 0] = east[:, -1] = 2 * METRES
    north, south = np.zeros((2, 6, 8))
    north[0], south[-1] = high, low
    ways = ((-5, 0, west, east), (5, 0, east, west), (0, 5, north, south), (0, -5, south, north))
    for u, v, out, into in ways:
        weather = wam.made_up(1, lat, lon, water, u, v)
        ahead = wam.track(weather, air=weather.water[0], longest_step=3600)
        close(ahead.edge * ahead.area, 20.5 * 5 * 3600 * out)
        back = wam.track(weather, rain=0, air=weather.water[1], longest_step=3600)
        close(back.edge * back.area, 20.5 * 5 * 3600 * into)
    # Inside, the flux through a side is the mean of the cells next to it. The first of two
    # steps has its middle after a quarter of the hour: still mostly the first wind.
    wind = np.random.default_rng(3).uniform(-3, 3, (2, 2, 1, 6, 8))
    flow = wam.Flow(wam.made_up(1, lat, lon, 20, *wind), longest_step=1800)
    moves, (u, v) = flow.moves(0)[0].between, 0.75 * wind[:, 0, 0] + 0.25 * wind[:, 1, 0]
    u, v = (x * 20 * 1800 for x in (u[2, 3:5].mean(), -v[2:4, 3].mean()))
    for name, kg in (("wind east-west", u * 2 * METRES), ("wind north-south", v * middle)):
        _, on, back = moves[name]
        close(on[0, 2, 3] - back[0, 2, 3], kg)


def both_ways(wam):
    """Rough weather that doesn't close: nothing negative, both directions agree."""
    random = np.random.default_rng(1)
    for n, wraps, most in ((1, False, 1), (2, True, 1), (5, False, 1), (5, False, -1)):
        water = [10 ** random.uniform(-2, 1, (n, 6, 8)) for _ in range(6)]
        steps = []
        for a, b in pairwise(water):
            size = 10 ** random.uniform(-2, most)
            south, east = (random.normal(0, size, (n, 7, 8)), random.normal(0, size, (n, 6, 9)))
            if wraps:
                east[..., -1] = east[..., 0]
            rain = random.uniform(0, 0.4, (6, 8)) * np.minimum(a, b).sum(0)
            rise = random.uniform(0, 0.4, (6, 8)) * b[0]
            steps.append(wam.make_moves(a, b, east, south, rain, rise, wraps=wraps))
        for x in steps:
            out, into = (x.edge_out + x.rain + x.vanished, x.edge_in + x.evaporation + x.appeared)
            for axis, on, back in x.between.values():
                assert min(on.min(), back.min()) >= 0, "a move is negative"
                out, into = (out + on + np.roll(back, 1, axis), into + back + np.roll(on, 1, axis))
            slack = min((x.before - out).min(), (x.after - into).min())
            assert slack > -1e-9 * x.before.max(), "a cell gives or gets too much"
            assert min(x.appeared.min(), x.vanished.min()) >= 0
            close(x.before - out + into, x.after)
        source, sink = np.zeros((2, 6, 8, 1))
        source[:3], sink[:, 4:] = 1, 1
        kg, chance = np.zeros((2, n, 6, 8, 1))
        there, total = 0, defaultdict(float)
        for x in steps:
            kg, books = step(wam.moves.forward, x, kg, source)
            there += (books["found"] * sink).sum()
        for x in steps[::-1]:
            chance, books = step(wam.moves.backward, x, chance, sink)
            for name, b in books.items():
                total[name] += b
        close((total["found"] * source).sum(), there)
        total = {name: b.sum() for name, b in total.items()}
        found = total["found"] + total["edge"] + total["appeared"] - total["vanished"]
        close(found + (chance[..., 0] * water[0]).sum(), total["tagged"])


def whole_run(wam):
    """The same through Flow, for a run in one go and in two halves."""
    random = np.random.default_rng(2)
    rough = lambda size: size * random.uniform(-1, 1, (7, 3, 8, 9))
    weather = wam.made_up(
        6, np.arange(50, 46, -0.5), np.arange(0, 4.5, 0.5), 6 + rough(5), rough(15), rough(15),
        abs(rough(1e-3)[:, 0]), abs(rough(1e-3)[:, 0]),
    )  # fmt: skip
    follow = lambda *data, **tags: wam.track(*data, **tags, longest_step=1800)
    source, sink = (wam.region([0, 48.5, 5, 50], weather), wam.region([2, 46, 5, 50], weather))
    halves = weather.isel(time=slice(0, 4)), weather.isel(time=slice(3, None))
    runs = {}
    for name, tag, other, parts in (("evaporation", source, sink, halves), ("rain", sink, source, halves[::-1])):  # fmt: skip
        output = follow(weather, **{name: tag})
        kg = wam.budget(output)
        close(kg.found + kg.edge + kg.in_air + kg.unexplained, kg.tagged)
        runs[name] = (output.found * other * output.area).sum()
        first = follow(parts[0], **{name: tag})
        second = follow(parts[1], **{name: tag}, air=first.in_air)
        close(first.found + second.found, output.found)
        close(second.in_air, output.in_air)
        close(second.tagged, output.tagged - first.tagged + first.in_air.sum("layer"))
        parts = follow(weather, **{name: tag}, every="2h")
        close(parts.found.sum("time"), output.found)
        close(parts.tagged[0], (weather[name] * tag)[1:3].sum("time") * 3600)
        assert list(parts.time.values) == list(weather.time.values[2::2])
    close(runs["evaporation"], runs["rain"])


def rain_in(wam):
    """Tagged rain is the rain in the data, label for label; still in the air: known."""
    lat, flux = np.arange(90, 59.9, -1.0), 1e-4 * np.arange(7)[:, None, None]
    weather = wam.made_up(6, lat, range(0, 10, 2), rain=flux, evaporation=flux)
    when = wam.during(weather, "2000-01-01T02", "2000-01-01T04")
    output = wam.track(weather, rain=when, longest_step=1000)
    assert output.steps == 6 * 4, "steps are longer than asked"
    close(output.tagged, 1e-4 * 7 * 3600)
    area = np.sin(np.deg2rad(np.minimum(lat + 0.5, 90))) - np.sin(np.deg2rad(lat - 0.5))
    close(output.area[:, 0], np.deg2rad(2) * 6.371e6**2 * area)
    # The part that was there at the start is exp(-sum of rain / water).
    r = 1e-4 * 3600 * np.arange(7) / 20
    old = sum(np.exp(-r[1:k].sum()) * (1 - np.exp(-r[k])) for k in (3, 4)) / r[3:5].sum()
    close(output.in_air.sum() / output.tagged.sum(), old, 0.01)


def globe(wam):
    """Around the earth: what leaves in the east comes in from the west."""
    weather = wam.made_up(24, [5, 0, -5], np.arange(-180, 180, 10.0), east=30, evaporation=1e-5)
    output = wam.track(weather, evaporation=wam.region([150, -5, 170, 5], weather))
    assert output.edge.sum() == 0, "water left over an edge that isn't there"
    assert output.in_air[0, :, 1].sum() > 1e-3 * output.in_air.sum(), "nothing came around"


def errors(wam):
    """Noise in the water changes nothing; missing evaporation shows, with its size."""
    random, rate, result = np.random.default_rng(0), 8 / 86400, []
    for noise, some in ((0, 1), (0.4, 1), (0, 0.5)):
        water = 20 + noise * random.normal(size=(73, 1, 9, 41))
        weather = wam.made_up(72, np.arange(2, -2.1, -0.5), np.arange(0, 20.1, 0.5), water, 100 / water,
                              rain=rate, evaporation=rate * some)  # fmt: skip
        tag = wam.region([14, -1, 16.5, 1], weather) * wam.during(weather, "2000-01-03T12")
        kg = wam.budget(wam.track(weather, rain=tag, longest_step=3600))
        result.append(np.array([kg.found, kg.unexplained]) / float(kg.tagged))
    clean, noisy, half = result
    assert abs(clean[1]) < 1e-9 and abs(noisy - clean).max() < 0.01, f"noise: {noisy}"
    close(half, [clean[0] / 2, clean[0] / 2], 0.03)


def on_levels(wam):
    """Water on five levels, by hand; units, order, dew and intervals of somebody else."""
    time = np.datetime64("2000-01-01", "ns") + np.arange(3) * np.timedelta64(6, "h")
    fine = time[0] + np.arange(4) * np.timedelta64(3, "h") + np.timedelta64(90, "m")
    grid = {"lat": [10.0, 11.0], "lon": [359.0, 360.0]}

    def variable(values, units, **dims):
        coords = dims | grid
        values = np.broadcast_to(values, [len(x) for x in coords.values()])
        return xr.DataArray(values.copy(), coords, attrs={"units": units})

    p = {"time": time, "plev": [1100.0, 900.0, 700.0, 500.0, 300.0]}  # one in the ground
    level = lambda *x: np.reshape([np.nan, *x], (5, 1, 1))
    south = np.reshape([1.0, 2.0], (2, 1))  # the second latitude is the northern one
    dew = np.reshape([3.0, -1.0, 2.0, 2.0], (4, 1, 1))
    data = xr.Dataset({
        "q": variable(level(8, 4, 2, -1) * south, "g kg^-1", **p),
        "u": variable(level(10, 20, 30, 40), "m s-1", **p), "v": variable(-5.0, "m/s", **p),
        "qs": variable(10 * south, "g/kg", time=time), "us": variable(5.0, "m/s", time=time),
        "vs": variable(-5.0, "m/s", time=time), "ps": variable(1000, "hPa", time=time),
    })  # fmt: skip
    data["plev"].attrs["units"] = "hPa"
    fluxes = xr.Dataset({"pr": variable(np.reshape([1.0, 3, 2, 6], (4, 1, 1)), "mm", time=fine),
                         "e": variable(dew, "mm", time=fine)})  # fmt: skip
    recipe = wam.Recipe("q", "u", "v", "pr", "e", "ps", dict(q="qs", u="us", v="vs"), "all")
    refused(wam.open_atmosphere, [data, fluxes], recipe, word="'q'")  # it has negative water
    air = wam.open_atmosphere([data, fluxes], recipe, trust=["q"])
    # Halfway: 1000-950 (ground), 950-800, 800-600, 600-400, 400-150 hPa. The negative
    # water of the top level is taken from the one below: 2 * 200 - 1 * 250 = 150.
    layers = wam.to_layers(air, [0.7])  # 700 hPa: in the middle of the 700 hPa level
    kg = np.array([[10 * 50, 8 * 150, 4 * 100], [4 * 100, 150, 0]]) * 0.1 / 9.80665
    close(layers.water[0, :, 1, 0], kg.sum(1))
    close(layers.water[0, :, 0, 0], 2 * kg.sum(1))  # north on top
    close(layers.east[0, :, 1, 0], (kg * [[5, 10, 20], [20, 30, 40]]).sum(1))
    close(layers.north, -5 * layers.water)
    close(layers.longitude, [-1, 0])
    rates = fluxes.assign(pr=fluxes.pr / 3 * 24, e=fluxes.e * 2.45e6 / 10800)
    rates["pr"].attrs["units"], rates["e"].attrs["units"] = "mm/day", "W m-2"
    begin = rates.time - np.timedelta64(90, "m")  # now the labels are the starts, with bounds
    rates["span"] = xr.concat([begin, begin + np.timedelta64(3, "h")], "n").T.drop_vars("time")
    rates = rates.assign_coords(time=begin.values)
    rates["time"].attrs["bounds"] = "span"
    for source in (fluxes, rates):
        air = wam.open_atmosphere([data, source], recipe, trust=["q"])
        assert np.isnan(air.rain[0]).all(), "nobody knows the rain before the first time"
        close(air.rain[1:, 0, 0], np.array([5, 8]) / 21600)  # with 1 mm of dew
        close(air.evaporation[1:, 0, 0], np.array([3, 4]) / 21600)
    five = wam.to_layers(air, 5).water[0, :, 1, 0]  # 200 hPa each
    close(five, np.array([10 * 50 + 8 * 150, 4 * 200, 150, 0, 0]) * 0.1 / 9.80665)
    two = wam.to_layers(air).water[0, :, 1, 0]  # the border at 803.17384 hPa
    close(two[0], (10 * 50 + 8 * (950 - 803.17384)) * 0.1 / 9.80665)
    data["all"] = variable(30.0, "kg m**-2", time=time)
    wet = wam.to_layers(wam.open_atmosphere([data, fluxes], recipe, trust=["q"]), 1)
    close(wet.water, 30)


def dew_point(wam):
    """At 20 degrees Celsius saturated air holds 2339 Pa of vapour (steam tables)."""
    close(wam.humidity(293.15, 1e5), 0.622 * 2339 / (1e5 - 0.378 * 2339), 2e-3)


def old_files(wam):
    """Layers from version 3 have other names; what is missing or impossible is refused."""
    new = wam.made_up(2, water=[20, 10], east=[1, 2], north=[3, 4], rain=1e-4, evaporation=2e-4)
    names = {"s": "water", "fx": "east", "fy": "north"}
    old = {
        f"{o}_{x}": new[n][:, i] for o, n in names.items() for i, x in enumerate(["lower", "upper"])
    }
    old = xr.Dataset(old | {"precip": new.rain, "evap": new.evaporation})
    for name, values in wam.open_forcing(old).items():
        close(values, new[name])
    refused(wam.open_forcing, old.drop_vars("evap"), word="evap")
    refused(wam.open_forcing, old.assign(precip=-old.precip), word="rain")


CASES = [
    paper, column, leftover, leak, lift, strong_wind, puff, alarm, outer_sides, both_ways, whole_run, rain_in,
    globe, errors, on_levels, dew_point, old_files,
]  # fmt: skip
