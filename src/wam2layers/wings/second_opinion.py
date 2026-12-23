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


# This comparison found one mistake in the core: strong mixing could swap all water of two layers,
# instead of mixing them completely. It was repaired on 23 December 2026.
exam = sys.modules["wam2layers.exam"]  # wam.exam is the function


def missed(mistakes):
    """The mistakes in the core that this comparison doesn't notice."""
    result = []
    for mistake in mistakes:
        try:
            broken = exam.copy(mistake)
            if max(difference(case(), broken) for case in CASES.values()) < 1e-9:
                result.append(mistake.name)
        except (ValueError, ArithmeticError, LookupError):
            pass  # it stops: that is noticed too
    return result


def main():
    warnings.simplefilter("ignore")
    print("Largest difference with the table, as part of the tagged water")
    for name, case in CASES.items():
        print(f"  {name:22}{difference(case()):10.0e}")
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
