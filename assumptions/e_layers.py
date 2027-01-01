"""E. What do we lose with two layers? Runs with 3, 5 and 10 layers, and a layer for each level.

uv run assumptions/e_layers.py eifel-short profile     # where to put the boundaries
uv run assumptions/e_layers.py eifel-short few         # 2 to 10 layers
uv run assumptions/e_layers.py eifel-short levels      # every level is a layer: an hour or more
uv run assumptions/e_layers.py eifel-short check       # do we get two layers back?
uv run assumptions/e_layers.py eifel-short why         # the wind, or the mixing?
"""

import sys

import numpy as np
import pandas as pd
from common import CASES, read_hour, run
from d_levels import USUAL

case, part = sys.argv[1:3]
# Only some of the variants, such as all_levels,_kvf_0
names = [name.replace("_", " ") for name in sys.argv[3:]]
BOUNDARY = 111  # the highest level of the upper layer in INSPIRE
GROUPS = np.where(np.arange(137, 72, -1) > BOUNDARY, 0, 1)[:, None, None]


def moisture_profile(numbers):
    """Return boundaries that divide the water of the whole case equally, as factors of the
    surface pressure: for 2 layers, half of the water is below it."""
    totals = 0
    factors = np.linspace(0, 1, 401)  # of the surface pressure
    for hour in pd.date_range(*CASES[case]["period"], freq="12h"):
        data = read_hour(case, hour)
        water = (data.q * (data.bottom - data.top)).transpose("level", ...).values
        edges = np.concatenate([data.top.values[:, :1] * 0, data.bottom.values], axis=1)
        above = np.concatenate([0 * water[:1], water]).cumsum(axis=0)
        sigma = edges[0] / data.sp.values
        for j in range(0, sigma.shape[1], 4):  # a part of the cells is enough
            for i in range(0, sigma.shape[2], 4):
                totals = totals + np.interp(factors, sigma[:, j, i], above[:, 0, j, i])
    totals = totals / totals[-1]
    return {
        n: [round(float(np.interp(1 - k / n, totals, factors)), 3) for k in range(1, n)]
        for n in numbers
    }


if part == "profile":
    print(case, moisture_profile([2, 3, 5, 10]))
if part == "few":
    variants = {"2 layers": {}}
    for n, boundaries in moisture_profile([2, 3, 5, 10]).items():
        for mixing in [3, 0]:
            variants[f"{n} layers of equal water, kvf {mixing}"] = {
                "boundaries": tuple(boundaries),
                "mixing": mixing,
            }
    run(case, "layers", variants)
if part == "levels":
    every_level = {"boundaries": "levels"}
    variants = {
        "all levels, kvf 0": every_level | {"mixing": 0},
        "all levels, kvf 3": every_level | {"mixing": 3},
        "all levels, mixed boundary layer": every_level
        | {"mixing": 0, "groups": "boundary layer"},
        "all levels, mixed boundary layer and rain": every_level
        | {"mixing": 0, "groups": "boundary layer and rain"},
        "22 levels, kvf 0": every_level | {"mixing": 0, "levels": USUAL},
        "22 levels, kvf 3": every_level | {"mixing": 3, "levels": USUAL},
        "all levels, kvf 0, 60 s": every_level | {"mixing": 0, "timestep": 60},
    }
    if names:
        variants = {name: variants[name] for name in names}
    run(case, "layers", variants)
if part == "check":
    # A layer for each level, but with one wind above level 111 and one below it, and mixed in the
    # same two groups after each step. That is the model with two layers, so it has to be equal
    run(
        case,
        "two layers again",
        {
            "two layers": {"boundaries": (BOUNDARY,), "mixing": 0},
            "levels in two groups": {
                "boundaries": "levels",
                "one_wind": BOUNDARY,
                "groups": GROUPS,
                "mixing": 0,
            },
        },
    )
if part == "why":
    # Two differences between two layers and all levels: one wind in each layer, and water that is
    # mixed in each layer. Here with only one of both
    every_level = {"boundaries": "levels", "mixing": 0}
    variants = {
        "two layers": {"boundaries": (BOUNDARY,), "mixing": 0},
        "one wind, not mixed": every_level | {"one_wind": BOUNDARY},
        "all winds, mixed": every_level | {"groups": GROUPS},
    }
    if names:
        variants = {name: variants[name] for name in names}
    run(case, "why", variants)
