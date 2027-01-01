"""A. At which boundary do two layers explain most of the wind shear?

uv run assumptions/a_shear.py eifel          # or eifel-short, africa

Water at different heights moves with different winds. With two layers, we only keep the difference between
the average wind in both. Shown is which part that is of all differences in the column (their variance,
weighted with the water): 100% would mean that the wind is the same everywhere in each layer. This is highest
where the wind differs most between the layers.
"""

import sys

import numpy as np
import pandas as pd
from common import CASES, GRAVITY, HERE, USUAL_BOUNDARY, make_layers, read_hour

case = sys.argv[1]
boundaries = {f"{x:.2f}": x for x in np.arange(0.5, 0.96, 0.05).round(2)}
boundaries |= {"usual formula": USUAL_BOUNDARY, "half of the water": "half"}

between, total = dict.fromkeys(boundaries, 0), 0
below = dict.fromkeys(boundaries, 0)
water = opposite = 0
for hour in pd.date_range(*CASES[case]["period"], freq="6h"):
    data = read_hour(case, hour)
    s = data.q * (data.bottom - data.top) / GRAVITY
    column = s.sum("level")
    for wind in [data.u, data.v]:
        mean = (s * wind).sum("level") / column
        total += float((s * (wind - mean) ** 2).sum())
    water += float(column.sum())
    for name, boundary in boundaries.items():
        layers = make_layers(data, (boundary,))
        lower, upper = (layers.sel(layer=x) for x in ["lower", "upper"])
        part = lower.s * upper.s / column
        shear = [lower[x] / lower.s - upper[x] / upper.s for x in ["fx", "fy"]]
        between[name] += float((part * (shear[0] ** 2 + shear[1] ** 2)).sum())
        below[name] += float(lower.s.sum())
        if (
            name == "usual formula"
        ):  # does the water in both layers move in opposite directions?
            along = lower.fx * upper.fx + lower.fy * upper.fy
            opposite += float(column.where(along < 0).sum())

table = pd.DataFrame(
    {
        "explained (%)": {k: 100 * v / total for k, v in between.items()},
        "water below (%)": {k: 100 * v / water for k, v in below.items()},
    }
)
print(table.round(1).to_string())
print(
    f"Wind in the layers more than 90° apart: {100 * opposite / water:.0f}% of the water"
)
print(f"Spread of the wind in a column: {np.sqrt(total / water):.1f} m/s")
table.round(2).to_csv(HERE / f"shear_{case}.csv")
