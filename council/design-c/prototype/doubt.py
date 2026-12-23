"""The sceptic's questions to design C: does the range catch a known truth, and what is missing from it?"""

import itertools

import numpy as np
import xarray as xr
from moves import follow
from prove_region import rhine
from weather import all_moves, raw, stored

HOUR = 3600
kvf = lambda k: lambda net: k * abs(net)  # noqa: E731


def coarse(field, k):
    m, n = field.shape[-2:]
    return field.reshape(*field.shape[:-2], m // k, k, n // k, k).sum((-3, -1))


def rain_from(w, tag, mixing, step=600, k=1, **options):
    """Follow rain (tag [M, N], from 12 to 23 h) back; maps on the original cells."""
    n = HOUR // step
    moves, _, held = all_moves(w, mixing, step, cells=k)
    big = tag.repeat(k, -1).repeat(k, -2)
    out = follow(moves, lambda i: big * (i >= 12 * n), backward=True, **options)
    return {name: coarse(v, k) for name, v in out.items()} | {"held": held}


def share(out, name="to ground", where=1):
    return float((out[name] * where).sum() / out["tagged"].sum())


def misplaced(a, b):
    a, b = a["to ground"], b["to ground"]
    return abs(a / a.sum() - b / b.sum()).sum() / 2


# A storm with a known truth. The upper layer blows three times as fast as the lower one, and rain equals
# evaporation. Without this difference in wind, mixing changes nothing at all: rain takes from both layers in
# proportion to their water, so both keep the same share of tagged water.
LOW, HIGH, RAIN, SLOW, FAST = 15.0, 10.0, 30 / 86400, 5.0, 15.0
METRES = 111089.56 * 0.25  # width of a cell, nearly the same at all latitudes of the storm
RAINS, EVAPORATES = (60, 64), (35, 50)  # columns of cells
LATITUDES = 5


def storm():
    one = np.ones((24, 2, LATITUDES, 81))
    layers = lambda low, high: one * np.array([low, high])[:, None, None]  # noqa: E731
    grid = xr.Dataset(coords={"latitude": np.linspace(0.5, -0.5, LATITUDES), "longitude": np.linspace(0, 20, 81)})
    rain = RAIN * one[:, 0]
    water = layers(LOW, HIGH)
    return dict(water=water, fx=water * layers(SLOW, FAST), fy=0 * water, rain=rain, evaporation=rain, grid=grid)


def truth(k, dt=20.0):
    """Share of the rain on RAINS, 12 to 23 h, that evaporated in EVAPORATES after 0 h. Not from the prototype.

    Back in time, water sits in points 100 m apart. In 20 s it moves exactly 1 point (lower layer) or 3 (upper), so
    nothing is smeared. The exchange between the layers is solved exactly in between.
    """
    net = RAIN * HIGH / (LOW + HIGH)  # upward: it replaces what rains out of the upper layer
    up, down = (1 + k) * net, k * net
    rates = np.array([[-(RAIN + down) / LOW, up / HIGH], [down / LOW, -up / HIGH]])
    values, vectors = np.linalg.eig(rates * dt)
    exchange = (vectors * np.exp(values) @ np.linalg.inv(vectors)).real
    x = (np.arange(81 * METRES / 100) + 0.5) * 100
    inside = lambda cells: (x > cells[0] * METRES) & (x < cells[1] * METRES)  # noqa: E731
    air, new, found = np.zeros((2, x.size)), inside(RAINS) / inside(RAINS).sum(), 0.0
    steps = round(23 * HOUR / dt)
    for i in range(steps):
        if i * dt < 11 * HOUR:  # 23 back to 12 h
            air += np.array([[LOW], [HIGH]]) / (LOW + HIGH) * new / (11 * HOUR / dt)
        found += (air[0] * inside(EVAPORATES)).sum() * RAIN / LOW * dt
        air = exchange @ air
        air = np.stack([np.roll(air[0], -1), np.roll(air[1], -3)])
    return found


if __name__ == "__main__":
    s = storm()
    tag, box = np.zeros((2, LATITUDES, 81))
    tag[:, slice(*RAINS)] = box[:, slice(*EVAPORATES)] = 1
    known = truth(6)
    print(f"1. storm, made with mixing 6. Rain from a box upwind: truth {known:.4f}")
    table = {}
    for mixing in (0, 3, 6, 10):
        got = table[mixing] = [share(rain_from(s, tag, kvf(mixing), 600 // k, k), where=box) for k in (1, 2, 4)]
        print(f"   mixing {mixing:2}: cells / 1, 2, 4:", *(f"{g:.4f}" for g in got), f" its own truth {truth(mixing):.4f}")
    low, high = table[0], table[10]
    for factor in (0, 2, 3):  # how much of the difference between whole and half cells do we add as doubt?
        ends = low[0] + factor * (low[1] - low[0]), high[0] + factor * (high[1] - high[0])
        caught = [m for m in (0, 3, 6, 10) if ends[0] <= truth(m) <= ends[1]]
        print(f"   range with {factor} x the effect of half cells: {ends[0]:.4f} to {ends[1]:.4f}, catches the truth for mixing {caught}")
    w = stored()
    print("2. Rhine: finer cells")
    runs = {k: rain_from(w, rhine, kvf(3), 600 // k, k) for k in (1, 2, 4)}
    for k, out in runs.items():
        print(f"   cells / {k}: misplaced against 4: {misplaced(out, runs[4]):.2%}", {n: round(share(out, n), 4) for n in ("to ground", "edge", "in air", "unexplained")}, f"held {out['held']:.2%}")
    print("3. How much is unexplained? The same moves, added up per cell over a longer time before we look")
    for name, options in (("rain over the hour", {}), ("rain at the hour, as in base", {"rain_time": "interpolate"})):
        moves, _, _ = all_moves(w, kvf(3), 300, **options)
        rest = np.array([m.unexplained.sum(0) for m in moves])[: 22 * 12]
        gone = [-np.minimum(rest.reshape(-1, n, 41, 41).sum(1), 0).sum() for n in (1, 12, 24, 132, 264)]
        water = moves[0].before.sum()
        print(f"   {name}: in 22 h, as a share of all water: 5 min, 1, 2, 11, 22 h:", *(f"{g / water:.1%}" for g in gone))

    print("4. Rhine from raw ERA5: every combination of the ends of the ranges")
    runs = {}
    two, eight = raw([1, 0.75, 0]), raw(np.linspace(1, 0, 9))
    for L, mixing, rest in itertools.product((2, 8), (0, 10), ("apart", "like its surroundings")):
        runs[L, mixing, rest] = rain_from(two if L == 2 else eight, rhine, kvf(mixing), unexplained=rest)
    centre = rain_from(two, rhine, kvf(3))
    fine = rain_from(two, rhine, kvf(3), 300, 2)
    found = {key: share(out) for key, out in runs.items()}
    for key, out in runs.items():
        print("  ", *key, f"found {found[key]:.4f}, misplaced against the centre {misplaced(out, centre):.1%}")
    one = [share(rain_from(two, rhine, kvf(m))) for m in (0, 10)] + [share(rain_from(eight, rhine, kvf(3)))]
    one += [share(rain_from(two, rhine, kvf(3), unexplained="like its surroundings")), share(centre)]
    print(f"   centre {share(centre):.4f}; one at a time {min(one):.4f} to {max(one):.4f}; all combinations {min(found.values()):.4f} to {max(found.values()):.4f}")
    print(f"   finer cells (centre): found {share(fine):.4f}, misplaced {misplaced(fine, centre):.1%}")
