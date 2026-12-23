"""The maintainer's part: does the self-test notice when one line of the model is broken?

Seven known answers in made-up air, so that they also run in an installed package, without data. Then the
model is loaded again with one line of its source changed, for each entry in MISTAKES. If
nothing notices, the exam fails, not the model. If a line isn't there any more, that is an error too.
"""
import math
import sys
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace

import numpy as np
import xarray as xr

HERE = Path(__file__).parent
MISTAKES = [  # what is broken, file, the line as it is, and as it shouldn't be
    ("no east wind", "book", '"east": dt * np.maximum(east, 0)', '"east": 0 * east'),
    ("half the west wind", "book", '"west": dt *', '"west": dt / 2 *'),
    ("south wind turned", "book", '"south": dt * np.maximum(-north, 0)', '"south": dt * np.maximum(north, 0)'),
    ("no rain", "book", '{"out": book.dt * book.air.rain *', '{"out": 0 * book.air.rain *'),
    ("half the evaporation", "book", "book.dt * book.air.evaporation", "book.dt / 2 * book.air.evaporation"),
    ("evaporation on top", "book", "kg[0] = book.dt", "kg[-1] = book.dt"),
    ("exchange turned", "book", 'return {"up": np.maximum(-net, 0), "down": arrive(np.maximum(net, 0)', 'return {"up": np.maximum(net, 0), "down": arrive(np.maximum(-net, 0)'),
    ("no mixing", "book", "wanted = book.mixing * np", "wanted = 0 * np"),
    ("mixing only up", "book", '{"up": kg, "down": arrive(kg, MOVES["up"])}', '{"up": kg, "down": 0 * kg}'),
    ("hidden unexplained water", "book", '"in": new - stay}', '"in": 0 * stay}'),
    ("no limit per cell", "book", "    fit_to_the_water(book)\n", ""),
    ("no short steps", "follow", "return min(max(n, math.ceil(need)), n * most)", "return n"),
    ("cell sizes ignored", "follow", 'both("fx") * self.dy', 'both("fx") * self.dy / 2'),
    ("backward: wrong water", "adjoint", "divide_by = ledger.water0", "divide_by = ledger.water1"),
    ("backward: old rain ignored", "adjoint", "chance += (s.ground.T @ part) * inside", "chance = (s.ground.T @ part) * inside"),
    ("backward: edge comes back", "adjoint", "        chance[outer] = 0\n", ""),
    ("backward: first step first", "exam", "reversed(list(enumerate(books)))", "enumerate(books)"),
]


def load(file=None, old=None, new=None):
    """The model from its source, with one line changed."""
    for name in ("ledger", "follow", "adjoint", "book"):
        text = (HERE / f"{name}.py").read_text()
        if name == file:
            assert text.count(old) == 1, f"'{old}' is not in {name}.py any more: repair the exam"
            text = text.replace(old, new)
        module = sys.modules[name] = ModuleType(name)
        module.__file__ = str(HERE / f"{name}.py")
        exec(compile(text, module.__file__, "exec"), module.__dict__)
    m = SimpleNamespace(**{n: sys.modules[n] for n in ("ledger", "follow", "adjoint", "book")})
    m.wrong_order = file == "exam"
    return m


def air(m, layers=1, rows=9, columns=9, water=8.0, after=None, east=0.0, north=0.0, rain=0.0, evaporation=0.0):
    full = lambda x, n: np.array(np.broadcast_to(np.asarray(x, float), (n, rows, columns)))
    return m.ledger.Air(full(water, layers), full(water if after is None else after, layers), full(east, layers),
                        full(north, layers), full(rain, 1)[0], full(evaporation, 1)[0])


def ledger(m, book):
    e = book.entries
    moves = {s: book.moves(s) for s in m.book.SIDES} | {"stay": book.stay()}
    return m.ledger.Ledger(book.before, book.after, moves, e["rain"]["out"], e["evaporation"]["in"], e["unexplained"]["in"], e["unexplained"]["out"])


def forward(m, books, tag=None, start=None):
    """tag: [column, tracer]; start: kg in each cell. Returns rain, edge, air."""
    shape, kg = books[0].before.shape, None if start is None else start.reshape(-1, 1).astype(float)
    ring = np.ones(shape, bool); ring[:, 1:-1, 1:-1] = False
    ring, rain, edge = ring.reshape(-1), 0, 0
    for b in books:
        s = m.ledger.make_shares(ledger(m, b), False, "spread")
        new = 0 if tag is None else s.new @ tag
        kg = np.zeros_like(new) if kg is None else kg
        rain, kg = rain + s.ground @ kg, s.move @ kg + new
        edge = edge + kg[ring].sum(axis=0); kg[ring] = 0
    return rain, edge, kg


def backward(m, books, tag):
    steps = enumerate(books) if m.wrong_order else reversed(list(enumerate(books)))
    shape = books[0].before.shape[1:]
    return m.adjoint.backward([(i, ledger(m, b)) for i, b in steps], lambda i: tag(i) if i is not None else np.zeros((math.prod(shape), 1)), shape)


def close(a, b, within=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert abs(a - b).max() <= within * max(abs(b).max(), 1e-300), f"{a.ravel()[:4]} instead of {b.ravel()[:4]}"


def four_winds(m):
    "8 mm moves on by a quarter per step: 4.5, 3, 0.5 downwind, in all four directions"
    start = np.zeros((1, 9, 9)); start[0, 4, 4] = 8
    for (row, column), wind in {(0, 1): dict(east=2), (0, -1): dict(east=-2), (-1, 0): dict(north=2), (1, 0): dict(north=-2)}.items():
        kg = forward(m, [m.book.make_book(air(m, **wind), 1)] * 2, start=start)[2].reshape(9, 9)
        close([kg[4 + row * k, 4 + column * k] for k in range(4)], [4.5, 3, 0.5, 0])


def column(m):
    "Two layers of still air: evaporation below, rain from both, and exchange and mixing between them"
    b = m.book.make_book(air(m, layers=2, rows=3, columns=3, water=10, rain=1, evaporation=1), 1, mixing=3)
    rain, _, kg = forward(m, [b] * 20, tag=np.ones((9, 1)))
    low = high = out = 0.0
    for _ in range(20):  # half the rain comes from each layer, so half a kg must go up; mixing is 3 times that
        up, down = low * (0.5 + 1.5) / 10, high * 1.5 / 10
        out += (low + high) * 0.05
        low, high = low * 0.95 - up + down + 1, high * 0.95 + up - down
    close([kg[4, 0], kg[13, 0], rain[4, 0]], [low, high, out])


def leak(m):
    "1 kg per step appears in 10 kg: when it rains after four steps, 4/14 of the rain is unexplained"
    books = [m.book.make_book(air(m, rows=3, columns=3, water=10 + k, after=11 + k, rain=k == 4), 1) for k in range(5)]
    r = backward(m, books, lambda i: np.ones((9, 1)))
    close([r["unexplained"][4, 0], r["air"][4, 0], r["tagged"][4, 0]], [4 / 14, 10 / 14, 1])


def order(m):
    "Evaporation in the first step only, rain in the last: the distance in between is known"
    books = [m.book.make_book(air(m, east=2, evaporation=0.1 * (k == 0), rain=0.1 * (k in (4, 5)), water=8), 1) for k in range(6)]
    rain = np.zeros((9, 9)); rain[4, 6] = 1
    found = backward(m, books, lambda i: rain.reshape(-1, 1))["evaporation"].reshape(9, 9)[4]
    chance = lambda n: np.array([math.comb(n, k) * 0.25**k * 0.75 ** (n - k) if k <= n else 0 for k in range(5)])
    # the rain of the 5th step also takes a little from the cell before the 6th. Compare the shapes
    kg = chance(3), chance(4)
    assert found[6] > 0, "evaporation in the first step isn't found"
    ratio = found[6:1:-1] / found[6]
    low, high = np.minimum(kg[0] / kg[0][0], kg[1] / kg[1][0]), np.maximum(kg[0] / kg[0][0], kg[1] / kg[1][0])
    assert (ratio >= low * 0.97 - 1e-12).all() and (ratio <= high * 1.03 + 1e-12).all(), f"{ratio}, not between {low} and {high}"


def edge(m):
    "All tagged water that blows to the edge is booked there, and none comes back"
    books = [m.book.make_book(air(m, east=2 * (-1) ** (k // 12), rain=0.1 * (k == 23)), 1) for k in range(24)]
    r = backward(m, books, lambda i: np.ones((81, 1)))
    f_edge = forward(m, books, start=np.eye(81)[:, [4 * 9 + 6]] * 8.0)
    chance = (f_edge[0] / 8).sum()  # the same cell in both directions
    close((r["air"] / 8)[4 * 9 + 6, 0], chance)


def both_ways(m):
    "Rough air that doesn't close: forward from every cell equals backward, all water has a place, nothing is negative"
    r = np.random.default_rng(1)
    noise = lambda n, size: size * r.uniform(-1, 1, (n, 7, 7))
    water = [5 + noise(3, 4) for _ in range(7)]
    books = [m.book.make_book(air(m, 3, 7, 7, water[k], water[k + 1], noise(3, 2), noise(3, 2), abs(noise(1, 1)), abs(noise(1, 1))), 1) for k in range(6)]
    for b in books:
        l = ledger(m, b)
        kg = np.array([*l.moves.values(), l.rain, l.evaporation, l.appeared, l.vanished])
        assert kg.min() > -1e-12, "a cell gives more than it has"
        arrived = sum(m.ledger.arrive(k, m.ledger.MOVES[n]) for n, k in l.moves.items())
        close((arrived + l.evaporation + l.appeared)[:, 1:-1, 1:-1], b.after[:, 1:-1, 1:-1])
    region = r.uniform(0, 1, (49, 1))
    back = backward(m, books, lambda i: region)
    there = (forward(m, books, tag=np.eye(49))[0] * region).sum(axis=0)
    inner = np.pad(np.ones((5, 5), bool), 1).reshape(-1)
    close(there[inner], back["evaporation"][inner, 0])
    close(sum(back[k].sum() for k in ("evaporation", "edge", "air", "unexplained")), back["tagged"].sum())


def strong_wind(m):
    "A wind of 2.5 cells per hour moves water by 2.5 cells, also with a step of an hour"
    lat, lon = 2.0 - np.arange(5), np.arange(12.0)
    dims, shape = ("time", "latitude", "longitude"), (2, 5, 12)
    dx = 111089.56 * (np.cos(np.deg2rad(0.5)) + np.cos(np.deg2rad(0.5))) / 2
    fields = {n: 0.0 for n in ("precip", "evap", "fy_lower", "fy_upper")} | {f"s_{x}": 10.0 for x in ("lower", "upper")}
    fields |= {f"fx_{x}": 10 * 2.5 * dx / 3600 for x in ("lower", "upper")}
    ds = xr.Dataset({n: (dims, np.full(shape, v)) for n, v in fields.items()},
                    coords=dict(time=np.array(["2000-01-01T00", "2000-01-01T01"], "M8[ns]"), latitude=lat, longitude=lon))
    w = m.follow.Weather(ds)
    n = w.parts(0, 3600)
    books = [m.book.make_book(w.step(0, p / n, (p + 1) / n), 3600 / n) for p in range(n)]
    start = np.zeros((2, 5, 12)); start[0, 2, 3] = 1
    kg = forward(m, books, start=start)[2].reshape(2, 5, 12).sum(axis=(0, 1))
    close(kg.sum(), 1)
    close((kg * lon).sum() - 3, 2.5, 0.01)


CASES = [four_winds, column, leak, order, edge, both_ways, strong_wind]


def failing(m):
    out = []
    for case in CASES:
        try:
            case(m)
        except (AssertionError, FloatingPointError, ValueError) as error:
            out.append((case.__name__, str(error)))
    return out


if __name__ == "__main__":
    t = perf_counter()
    print("as it is:", failing(load()) or "all pass", f"({perf_counter() - t:.2f} s)")
    missed = 0
    for name, *change in MISTAKES:
        noticed = [case for case, _ in failing(load(*change))]
        missed += not noticed
        print(f"{name:28} noticed by {', '.join(noticed) or 'NOBODY'}")
    print(f"{missed} of {len(MISTAKES)} mistakes missed; {perf_counter() - t:.1f} s")
