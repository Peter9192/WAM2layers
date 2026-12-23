"""Compare the core with table.py: `python -m wam2layers.wings.second_opinion`.

With `--mistakes` it also repeats the comparison for each known mistake in the core (about a minute).

Known answers are few and simple. This asks two models, written apart, the same question in rough
random weather. It can't show mistakes that both make: both follow the same description.
"""

import sys
import warnings

import numpy as np

import wam2layers as wam
from wam2layers.wings import table


def rough(seed=0, layers=3, latitude=(50, 49, 48, 47, 46), longitude=range(6), wind=8.0, hours=5):
    """Random weather with everything in it. Far less smooth than the real one."""
    draw, size = np.random.default_rng(seed), (hours + 1, layers, len(latitude), len(longitude))
    ground = hours + 1, *size[2:]
    water = 20 / layers * (1 + 0.3 * draw.uniform(-1, 1, size))
    east, north = wind * draw.normal(size=(2, *size)) + wind / 2
    rain, evaporation = draw.uniform(0, 3e-4, (2, *ground))
    grid = dict(latitude=latitude, longitude=longitude, hours=hours)
    return wam.made_up(
        water=water, east=east, north=north, rain=rain, evaporation=evaporation, **grid
    )


def globe(seed=1):
    return rough(seed, 2, range(90, -91, -15), range(-180, 180, 15), hours=3)


def difference(forcing, core=wam, mixing=3, seed=5):
    """The largest difference between core and table, as part of the tagged water; both directions."""
    tag = forcing.rain.copy(data=np.random.default_rng(seed).uniform(0, 1, forcing.rain.shape))
    worst = 0.0
    for question in ("rain", "evaporation"):
        found, kg = table.follow(forcing, mixing=mixing, **{question: tag})
        output = core.track(forcing, mixing=mixing, **{question: tag})
        total = core.budget(output)
        gaps = [abs(output.found * output.area - found).max()]
        gaps += [abs(total[name] - kg[name]) for name in kg]
        gap = float(max(gaps) / kg["tagged"])
        worst = max(worst, gap if np.isfinite(gap) else np.inf)
    return worst


CASES = {
    "3 layers": rough,
    "wide cells": lambda: rough(3, longitude=range(0, 12, 2)),
    "steps must be split": lambda: rough(
        4, 5, (50, 49.8, 49.6, 49.4), np.arange(5) / 5, 12, hours=2
    ),
    "1 layer": lambda: rough(2, layers=1),
    "a globe with poles": globe,
}


# The one difference that this comparison found; WING.md has the numbers.
# The core lets draughts swap ALL water of two layers. That is more than mixing: the tag changes
# places. Completely mixed is when both have the same tagged part: a * b / (a + b).
exam = sys.modules["wam2layers.exam"]  # wam.exam is the function
REPAIR = [
    exam.Mistake(
        "swap no more than complete mixing (1)", "moves",
        "room = np.minimum(room, np.roll(room, -1, 0))",
        "mixed = room * ratio(np.roll(room, -1, 0), room + np.roll(room, -1, 0))\n"
        "    room = np.minimum(room, np.roll(room, -1, 0))",
    ),
    exam.Mistake(
        "swap no more than complete mixing (2)", "moves",
        "up, down = np.maximum(-net, 0), np.maximum(net, 0)",
        "swap = np.minimum(swap, mixed)\n    up, down = np.maximum(-net, 0), np.maximum(net, 0)",
    ),
]  # fmt: skip


def missed(mistakes):
    """The mistakes in the core that this comparison doesn't notice."""
    result = []
    for mistake in mistakes:
        try:
            broken = exam.copy(*REPAIR, mistake)
            if max(difference(case(), broken) for case in CASES.values()) < 1e-9:
                result.append(mistake.name)
        except (ValueError, ArithmeticError, LookupError):
            pass  # it stops: that is noticed too
    return result


def main():
    warnings.simplefilter("ignore")
    repaired = exam.copy(*REPAIR)
    print("Largest difference with the table, as part of the tagged water")
    print(f"{'':24}{'the core':>10}{'with complete mixing at most':>32}")
    for name, case in CASES.items():
        weather = case()
        print(f"  {name:22}{difference(weather):10.0e}{difference(weather, repaired):32.0e}")
    if "--mistakes" not in sys.argv:
        return
    mistakes = [m for m in exam.MISTAKES if m.file in ("moves", "flow")]
    names = missed(mistakes)
    print(
        f"Of {len(mistakes)} mistakes in moves.py and flow.py, it notices {len(mistakes) - len(names)}."
    )
    print("Not:", "; ".join(names))


if __name__ == "__main__":
    main()
