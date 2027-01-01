"""D. How many levels of the input do we need? Always two layers, made from more or fewer levels.

uv run assumptions/d_levels.py eifel-short       # or africa
uv run assumptions/d_levels.py eifel-short check # only the water and transport in each layer
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from common import CASES, GRAVITY, make_layers, read_hour, run

from wam2layers.datasets import era5
from wam2layers.utils.grid import cos, select_domain

# The levels from 200 hPa down. From there to the top of the atmosphere, points_to_layers assumes
# that the humidity decreases to 0
PRESSURES_37 = [200, 225, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750]
PRESSURES_37 += [775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
PRESSURES_13 = [200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
PRESSURES_7 = [250, 500, 600, 700, 850, 925]  # CMIP6 has these six, and 50 hPa
USUAL = era5.LEVELS

variants = {
    "137 model levels": {},
    "69 model levels": {"levels": list(range(1, 138, 2))},
    "22 model levels (usual)": {"levels": USUAL},
    "11 model levels": {"levels": USUAL[1::2]},
    "6 model levels": {"levels": [60, 90, 105, 115, 125, 134]},
    "37 pressure levels": {"pressures": PRESSURES_37},
    "13 pressure levels": {"pressures": PRESSURES_13},
    "7 pressure levels": {"pressures": PRESSURES_7},
    "7 pressure levels, right total": {"pressures": PRESSURES_7, "right_total": True},
    "6 model levels, right total": {
        "levels": [60, 90, 105, 115, 125, 134],
        "right_total": True,
    },
}


def check(case_name):
    """Compare the water and its transport in each layer with those of all levels, every 6 hours."""
    case = CASES[case_name]
    rows = {name: [] for name in variants}
    ecmwf = {
        name: select_domain(
            xr.open_dataarray(f"{case['folder']}/ERA5_{name}.nc"), case["box"]
        )
        for name in ["viwve", "viwvn"]
    }
    totals = []
    for hour in pd.date_range(*case["period"], freq="6h"):
        data = read_hour(case_name, hour)
        weights = cos(data.latitude)

        def mean(x, weights=weights):
            return float(x.weighted(weights).mean())

        truth = make_layers(data)
        for name, settings in variants.items():
            layers = make_layers(data, **settings)
            row = {}
            for layer in ["lower", "upper"]:
                a, b = layers.sel(layer=layer), truth.sel(layer=layer)
                row[f"water, {layer} (%)"] = 100 * (mean(a.s) / mean(b.s) - 1)
                error = np.hypot(a.fx - b.fx, a.fy - b.fy)
                row[f"transport, {layer}: wrong part (%)"] = (
                    100 * mean(error) / mean(np.hypot(b.fx, b.fy))
                )
            rows[name].append(row)

        # Is our sum over the levels right? ECMWF calculated the same from all levels
        here = {"valid_time": hour}
        file = f"{case['folder']}/ERA5_{hour:%Y-%m-%d}_tcwv.nc"
        vapour = select_domain(xr.open_dataarray(file), case["box"]).sel(here)
        fx, fy = (ecmwf[name].sel(here) for name in ["viwve", "viwvn"])
        ours = truth.sum("layer").isel(time=0)
        high = (data.q * (data.bottom - data.top) / GRAVITY).isel(time=0)
        totals.append(
            {
                "water compared with ECMWF (%)": 100
                * (mean(ours.s) / mean(vapour) - 1),
                "transport: wrong part (%)": 100
                * mean(np.hypot(ours.fx - fx.values, ours.fy - fy.values))
                / mean(np.hypot(fx, fy)),
                "water above 391 hPa (%)": 100
                * mean(high.sel(level=slice(73, 90)).sum("level"))
                / mean(vapour),
            }
        )
    table = pd.DataFrame({name: pd.DataFrame(x).mean() for name, x in rows.items()}).T
    print(table.round(2).to_string())
    print(pd.DataFrame(totals).mean().round(3).to_string())
    table.round(3).to_csv(f"{sys.path[0]}/levels_{case_name}.csv")


if __name__ == "__main__":
    if sys.argv[2:] == ["check"]:
        check(sys.argv[1])
    else:
        run(sys.argv[1], "levels", variants)
