"""Does an exam of known answers notice deliberate mistakes? Each mistake is a changed copy of moves.py."""

import sys
import types
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("moves.py").read_text()
MISTAKES = {
    "none": ("", ""),
    "wind turned around": ("east, south = moves.east * from_x", "east, south = -moves.east * from_x"),
    "east wind halved": ("east, south = moves.east * from_x", "east, south = moves.east / 2 * from_x"),
    "south wind halved": ("moves.south * from_y", "moves.south / 2 * from_y"),
    "tagged water never rains": ('"to ground": -moves.to_ground * share', '"to ground": -0 * moves.to_ground * share'),
    "rain from the lowest layer only": ("rain * held / held.sum(0)", "rain * (np.arange(len(held)) == 0)[:, None, None]"),
    "evaporation into the top layer": ("from_ground[0] = evaporation", "from_ground[-1] = evaporation"),
    "no mixing": ("np.minimum(mixing(net), limit - abs(net))", "0 * net"),
    "no limit on mixing": ("np.minimum(mixing(net), limit - abs(net))", "mixing(net)"),
    "no limit on the exchange": ("net = np.clip(net, -limit, limit)", "limit = np.maximum(limit, abs(net))"),
    "no limit on the wind": ("np.minimum(giver_x, taker_x)", "1"),
    "wind limited one way only": ("np.minimum(giver_x, taker_x)", "giver_x"),
    "unexplained water hidden": ("vanishes = np.maximum(-moves.unexplained, 0)", "vanishes = 0 * moves.unexplained"),
    "divided by the wrong water": ("share = tagged / moves.before", "share = tagged / moves.after"),
    "up and down not swapped when reversed": ("self.down, self.up,", "self.up, self.down,"),
}  # fmt: skip
kvf = lambda k: lambda net: k * abs(net)  # noqa: E731


def steps_on_paper(m):
    """8 kg in a cell; a quarter moves on, east or south, in each of two steps. What is where?"""
    worst = 0
    for turn in (False, True):
        flip = (lambda a: a.swapaxes(-1, -2)) if turn else (lambda a: a)
        row, none = np.full((1, 1, 9), 8.0), np.zeros((1, 9))
        sides, still = np.full((1, 1, 10), 2.0), np.zeros((1, 2, 9))
        winds = (flip(still), flip(sides)) if turn else (sides, still)
        toy, _ = m.make_moves(flip(row), flip(row), *winds, flip(none), flip(none), kvf(3))
        start = np.zeros((1, 1, 9))
        start[..., 2] = 8
        got = flip(m.follow([toy, toy], lambda i: flip(none), flip(start))["in air"])[0, 0, 2:5]
        worst = max(worst, abs(got - [4.5, 3, 0.5]).max())
    return worst, 1e-9


def rain_from_the_coast(m):
    """Steady wind, rain equals evaporation: the share from land is 1 - exp(-E x / F)."""
    E, W, u, dx, dt = 4 / 86400, 25.0, 10.0, 100e3, 3600
    x = (np.arange(30) + 0.5) * dx
    water, rain = np.full((1, 1, 30), W * dx), np.full((1, 30), E * dx * dt)
    steady, _ = m.make_moves(water, water, np.full((1, 1, 31), W * u * dt), np.zeros((1, 2, 30)), rain, rain, kvf(3))
    share = m.follow([steady] * 480, lambda i: np.ones((1, 30)))["in air"][0, 0] / (W * dx)
    return abs(share - (1 - np.exp(-E * x / W / u))).max(), 0.02


def storm_with_shear(m):
    """Rain from a box upwind, when the upper layer blows faster; the truth is calculated without a grid."""
    import weather
    from doubt import EVAPORATES, LATITUDES, RAINS, storm, truth

    original, weather.make_moves = weather.make_moves, m.make_moves
    moves, _, _ = weather.all_moves(storm(), kvf(6), 600)
    weather.make_moves = original
    tag, box = np.zeros((2, LATITUDES, 81))
    tag[:, slice(*RAINS)] = box[:, slice(*EVAPORATES)] = 1
    out = m.follow(moves, lambda i: tag * (i >= 72), backward=True)
    return abs((out["to ground"] * box).sum() / out["tagged"].sum() / truth(6) - 1), 0.06


def wild_weather(m):
    """Random weather: no negative water, all water has an address, and both directions agree."""
    rng, worst = np.random.default_rng(1), 0
    for _ in range(40):
        L = rng.integers(1, 6)
        size, states = 10 ** rng.uniform(-2, 1), [10 ** rng.uniform(-3, 1, (L, 8, 10)) for _ in range(4)]
        moves = []
        for a, b in zip(states, states[1:]):
            rain, evap = (rng.uniform(0, 0.4, (8, 10)) * w for w in (np.minimum(a, b).sum(0), b[0]))
            x, y = rng.normal(0, size, (L, 8, 11)), rng.normal(0, size, (L, 9, 10))
            moves.append(m.make_moves(a, b, x, y, rain, evap, kvf(3))[0])
        here, there = np.zeros((2, 8, 10))
        here[:4], there[:, 5:] = 1, 1
        ahead = m.follow(moves, lambda i: here)
        back = m.follow(moves, lambda i: there, backward=True)
        total = sum(v.sum() for k, v in ahead.items() if k != "tagged") / ahead["tagged"].sum()
        both = (ahead["to ground"] * there).sum() / max((back["to ground"] * here).sum(), 1e-30)
        lowest = min(ahead["in air"].min(), back["in air"].min()) / states[-1].max()
        # all water of the start tagged, and all evaporation: the share must stay between 0 and 1
        full = m.follow(moves, lambda i: np.ones((8, 10)), states[0])["in air"] / states[-1]
        worst = max(worst, abs(total - 1), abs(both - 1), -lowest, full.max() - 1)
    return worst, 1e-9


EXAM = [steps_on_paper, rain_from_the_coast, storm_with_shear, wild_weather]

if __name__ == "__main__":
    np.seterr(all="ignore")
    print(f"{'':40}", *(f"{case.__name__:>20}" for case in EXAM))
    for name, (right, wrong) in MISTAKES.items():
        assert right in SOURCE, name
        m = types.ModuleType("broken")
        sys.modules["broken"] = m
        exec(SOURCE.replace(right, wrong, 1) if right else SOURCE, m.__dict__)
        cells = []
        for case in EXAM:
            try:
                error, allowed = case(m)
            except ValueError:  # the model itself refuses
                error, allowed = np.inf, 0
            cells.append(f"{error:9.1e} {'ok' if error <= allowed else 'FAILS':>5}")
        print(f"{name:40}", *(f"{c:>20}" for c in cells))
