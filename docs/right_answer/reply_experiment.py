"""Limit 1/2 or 1 on the wind, and the vertical flux, for REPLY.md:

python reply_experiment.py <folder with config-eiffel.yaml, or - to skip it> [<file with a day of global forcing>]

Output: reply_experiment.txt. The global day there is ERA5 of 1 January 2020 at 0.25 degree.

Compared with the best solution: the better scheme on a grid 4 times finer for Eiffel (from
`python -m wam2layers.numerics eiffel`, in my_output/eiffel), and on the same grid for the Arctic.
"Limit L" is |fx| dt + |fy| dt <= L * water in the cell, in `stabilize_fluxes`. `main` has 1/2.
"""

import sys

import numpy as np
import xarray as xr

from wam2layers.numerics.budget import load, run_all
from wam2layers.numerics.case import Case, load_case
from wam2layers.numerics.main_scheme import track_main
from wam2layers.numerics.measures import misplaced, summary
from wam2layers.numerics.scheme import track


def settings(dt, limit, repaired):
    # track_main has the limit 1/2 for a time step of our choice, so limit 1 is half that step
    wind_limit = 0.5 * dt / limit if limit else False
    return dict(model=track_main, timestep=float(dt), wind_limit=wind_limit, bug_area=not repaired)


def arctic(day):
    """One day, with the domain and region of simplify (discussion/warn_about_time_step.py)."""
    data = xr.open_dataset(day).sel(longitude=slice(-60, 60), latitude=slice(89, 55)).load()
    lat, lon = data.latitude.values.astype(float), data.longitude.values.astype(float)
    layers = lambda name: np.stack([data[f"{name}_{k}"].values for k in ("upper", "lower")], axis=1)
    inside = (lat[:, None] >= 78) & (lat[:, None] <= 84) & (lon >= -10) & (lon <= 20)
    end = 3600.0 * (len(data.time) - 1)
    return Case(
        lat, lon, layers("s"), layers("fx"), layers("fy"), data.evap.values, data.precip.values,
        inside.astype(float), 3600.0, 0.0, end, 0.0, end,
    )  # fmt: skip


def table(case, folder, steps, best, shortest):
    limits = {"1/2": 0.5, "1": 1.0}
    runs = {}
    for repaired in (False, True):
        for dt in steps:
            for name, limit in limits.items():
                runs[dt, name, repaired] = settings(dt, limit, repaired)
        runs[shortest, "none", repaired] = settings(shortest, None, repaired)
    names = {key: "reply: " + " ".join(map(str, key)) for key in runs}
    results = run_all(case, folder, {names[key]: runs[key] for key in runs})
    s = summary(case, best)
    print(f"best: found {s['found']:.2f} land {s['land']:.2f} distance {s['distance']:.0f}\n")
    print("Fv repaired  step limit   found   land  km  created  removed   misplaced: best  shortest step")
    for (dt, limit, repaired), name in names.items():
        r = results[name]
        s = summary(case, r)
        total = (r["tagged"] * case.area[:, None]).sum()
        created, removed = (100 * (r[k] * case.area[:, None]).sum() / total for k in ("gains", "clipped"))
        short = results[names[shortest, "none", repaired]]["track"]
        print(
            f"{str(repaired):11} {dt:5} {limit:>5} {s['found']:7.2f} {s['land']:6.2f} {s['distance']:5.0f}"
            f" {created:8.4f} {removed:7.4f} {misplaced(case, r['track'], best['track']):14.2f}"
            f" {misplaced(case, r['track'], short):8.2f}"
        )


if __name__ == "__main__":
    if sys.argv[1] != "-":
        print("== Eiffel, two weeks")
        best = load("my_output/eiffel", "best: refine 4")
        table(load_case(f"{sys.argv[1]}/config-eiffel.yaml"), "my_output/eiffel", (240, 480, 600, 720, 900, 1200), best, 60)
    if len(sys.argv) > 2:
        print("\n== Arctic, one day, 55-89N")
        case = arctic(sys.argv[2])
        if not case.tag.any():
            sys.exit("This file doesn't reach the region (78-84N)")
        table(case, "my_output/arctic", (60, 120, 240, 480, 600), track(case, timestep=1200.0), 20)
