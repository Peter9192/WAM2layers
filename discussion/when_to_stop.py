"""Three signals that a time step is too long, for three limits on the wind, on one day (20 hours).

    python discussion/when_to_stop.py <file with a day of global forcing>

Signals: limited cells, movement of tracked water that is held back, and created water (part of the
tagged water). Compared with: misplaced, against a much shorter step. Vertical flux as in main.
Eiffel is in five-packages/discussion/limit_scan.txt and held_back.txt.
"""

import contextlib
import io
import sys

import numpy as np
import xarray as xr

import wam2layers as model

original_upwind = model.upwind
now = {}


def stability_limit(fx, fy, storage, timestep):
    wind = np.abs(fx) + np.abs(fy)
    with np.errstate(divide="ignore"):
        keep = np.minimum(1, now["limit"] * storage / (wind * timestep))
    now.update(wind=wind, keep=keep)
    now["cells"].append((keep < 1).mean())
    return keep


def upwind(flux, share, axis):
    if axis == 2:  # once per step
        moving = now["wind"] * share
        now["moving"] += moving.sum()
        now["held"] += (moving * (1 - now["keep"])).sum()
    return original_upwind(flux, share, axis)


model.stability_limit, model.upwind = stability_limit, upwind


def run(forcing, region, direction, timestep, limit):
    now.update(limit=limit, cells=[], moving=0, held=0)
    with contextlib.redirect_stdout(io.StringIO()):
        outputs = xr.concat(model.track(forcing, region, direction, timestep), "time").sum("time")
    area = model.describe_grid(forcing)[2]
    if direction == "backward":
        found, tagged = outputs.e_track, outputs.tagged_precip
    else:
        found, tagged = outputs.p_track_upper + outputs.p_track_lower, outputs.tagged_evap
    created = float((outputs.gains * area).sum() / (tagged * area).sum())
    signals = np.mean(now["cells"]), now["held"] / now["moving"], created
    return (found * area).values.astype(float), signals


# The first 20 hours: a whole number of steps for all steps below
globe = xr.open_dataset(sys.argv[1]).isel(time=slice(21))
cases = {  # domain and tagged box: west, south, east, north; and the step of the reference
    "Rhine": ((-60, 25, 40, 75), (4, 47, 9, 52), 60),
    "Amazon": ((-90, -30, -20, 20), (-65, -10, -55, 0), 60),
    "Arctic": ((-60, 55, 60, 89), (-10, 78, 20, 84), 20),
    "Southern Ocean": ((-60, -80, 40, -35), (-10, -60, 0, -50), 60),
}
print("case            direction  step limit |  cells   held   created | misplaced")
for name, ((w, s, e, n), (w1, s1, e1, n1), short) in cases.items():
    part = globe.sel(longitude=slice(w, e), latitude=slice(n, s)).load()
    lat, lon = part.latitude, part.longitude
    region = ((lat >= s1) & (lat <= n1) & (lon >= w1) & (lon <= e1)).astype(float)
    for direction in ("backward", "forward"):
        truth = None
        steps = [(short, 0.5)] + [
            (t, x) for t in (240, 480, 600, 720, 900, 1200) for x in (0.5, 0.8, 1)
        ]
        for timestep, limit in steps:
            found, (cells, held, created) = run(part, region, direction, timestep, limit)
            truth = found if truth is None else truth
            misplaced = np.abs(found / found.sum() - truth / truth.sum()).sum() / 2
            print(
                f"{name:15} {direction:9} {timestep:5} {limit:5} | {cells:6.2%} {held:6.2%}"
                f" {created:9.4%} | {misplaced:6.2%}",
                flush=True,
            )
