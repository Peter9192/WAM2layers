"""Made-up cases for the limit on the wind, with the original functions of `main`.

    PYTHONPATH=runs/main_pr/src .venv/bin/python discussion/limit_cases.py

runs/main_pr is a checkout of `main`. All water in the middle cell is tagged. If that cell loses more
than it has, the model creates water. The numbers: water created in the middle cell, as a part of what it had.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import xarray as xr

from wam2layers.tracking import core, forwardtrack
from wam2layers.utils.grid import get_grid_info

N = 7
MID = N // 2, N // 2
coords = {"latitude": np.arange(3.0, -4, -1), "longitude": np.arange(-3.0, 4)}
config = SimpleNamespace(timestep=600, kvf=3, periodic_boundary=False)
silent = SimpleNamespace(track_stability_correction=lambda *_: None)
i = np.arange(N) - N // 2
ONE = np.ones((N, N))
# Almost 0 in the middle, as `main` can't handle exactly 0
AWAY_X, AWAY_Y = np.sign(i + 1e-9) * ONE, -np.sign(i + 1e-9)[:, None] * ONE
AWAY_X[:, N // 2] = AWAY_Y[N // 2] = 1e-9


def stabilizer(limit):
    """`stabilize_fluxes` of `main` with another number instead of 1/2."""
    source = inspect.getsource(core.stabilize_fluxes)
    assert source.count("1 / 2 *") == 2
    scope = dict(vars(core))
    exec(source.replace("1 / 2 *", f"{limit} *"), scope)
    return scope["stabilize_fluxes"]


def field(values):
    return xr.DataArray(np.array(values, "f8"), coords, ("latitude", "longitude"))


def step(limit, s0, s1, courant_x, courant_y):
    """One forward step; the wind is given as the part of 10 mm that moves per step."""
    F = xr.Dataset({name: field(0 * ONE) for name in ("precip", "evap")})
    a, dy, dx = get_grid_info(F.assign(x=field(ONE)))
    for layer in ("upper", "lower"):
        amount = 10 * a[:, None] / config.timestep
        F[f"fx_{layer}"], F[f"fy_{layer}"] = field(courant_x * amount), field(courant_y * amount)
    S0, S1 = (xr.Dataset({"s_upper": field(u), "s_lower": field(low)}) for u, low in (s0, s1))
    stabilizer(limit)(F, S0, silent, config, None)
    F["f_vert"] = core.calculate_fz(F, S0, S1, config.timestep, config.kvf)
    names = "p_track_upper", "p_track_lower", "tagged_evap", "losses", "gains"
    output = xr.Dataset({name: field(0 * ONE) for name in names})
    middle = np.zeros((N, N))
    middle[MID] = 1
    output["s_track_upper_restart"], output["s_track_lower_restart"] = (field(s * middle) for s in s0)
    forwardtrack.forwardtrack(F, S1, S0, 0, output, config)
    return output


wet = 10 * ONE
dry_middle = wet.copy()
dry_middle[MID] = 1
same = (wet, wet)
cases = {
    "uniform wind, uniform water": (same, same, 3 * ONE, 3 * ONE),
    "wind blows away from the middle": (same, same, 3 * AWAY_X, 3 * AWAY_Y),
    "uniform wind, 10 times drier in the middle": ((dry_middle,) * 2,) * 2 + (3 * ONE, 0 * ONE),
    "uniform wind, all water goes to the upper layer": (same, (2 * wet, 0.01 * wet), 3 * ONE, 0 * ONE),
}
limits = (0.5, 0.75, 1.0)
print(f"{'water created in the middle, for limit':50}", *(f"{limit:6}" for limit in limits))
for name, (s0, s1, x, y) in cases.items():
    had = s0[0][MID] + s0[1][MID]
    print(f"{name:50}", *(f"{float(step(L, s0, s1, x, y).gains[MID]) / had:6.0%}" for L in limits))

print("\nWind that moves 90% of a cell per step: how far does the water move in one step?")
for limit in limits:
    out = step(limit, same, same, 0.9 * ONE, 0 * ONE).s_track_lower_restart
    print(f"limit {limit:4}: {float((out * i).sum() / out.sum()):.2f} cells")
