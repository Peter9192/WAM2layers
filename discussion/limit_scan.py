"""Limits between 1/2 and 1 on the wind, for steps of 480 to 1200 s: where does it break?

    ../_shared/heavy.sh .venv/bin/python discussion/limit_scan.py runs/eiffel/config.yaml

The number is that in `stabilize_fluxes` of `main`. "1, fits": limit 1, and the vertical flux gets
at most what the wind and evaporation leave behind in a cell, so that no cell loses more than it has.
Reference: steps of 60 s with the same vertical flux. "repaired": rain and evaporation count in it.
Takes about 12 minutes.
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
from wind_limit import flows

from wam2layers.tracking import run
from wam2layers.tracking.grid import cell_sizes

original = yaml.safe_load(Path(sys.argv[1]).read_text())
folder = Path("runs/limit_scan")
folder.mkdir(parents=True, exist_ok=True)
add_vertical_flows = run.add_vertical_flows


def fitting(x, y, fluxes, storage, next_storage, area, config):
    flows = add_vertical_flows(x, y, fluxes, storage, next_storage, area, config)
    real = flows.reversed() if config.tracking_direction == "backward" else flows
    out = np.maximum(real.x[..., 1:], 0) - np.minimum(real.x[..., :-1], 0) + real.leaving
    out += np.maximum(real.y[..., 1:, :], 0) - np.minimum(real.y[..., :-1, :], 0)
    left = np.maximum(storage / config.timestep - out, 0).min(axis=0) / (1 + config.kvf)
    return replace(flows, z=np.clip(flows.z, -left, left))


def track(step, limit, repaired):
    name = f"{step}-{limit}-{'repaired' if repaired else 'main'}"
    config = folder / "config.yaml"
    options = {"timestep": step, "output_folder": str(folder / name)}
    config.write_text(yaml.safe_dump(original | options))
    run.horizontal_flows = flows(1.0 if limit == "1, fits" else limit)
    run.add_vertical_flows = fitting if limit == "1, fits" else add_vertical_flows
    run.SURFACE_FLUXES_IN_VERTICAL_FLUX = repaired
    start = time.time()
    run.run_experiment(config)
    seconds = time.time() - start
    with xr.open_mfdataset(str(folder / name / "*.nc")) as ds:
        total = ds[["e_track", "tagged_precip", "gains", "losses"]].sum("time").load()
    total = total * cell_sizes(total)[0]
    rain = float(total.tagged_precip.sum())
    lost = float(total.losses[1:-1, 1:-1].sum()) / rain
    return total.e_track.values, rain, float(total.gains.sum()) / rain, lost, seconds


print("vertical  step  limit     found  misplaced     gained       lost   time", flush=True)
for repaired, limits, steps in [
    (False, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, "1, fits"], [480, 600, 720, 900, 1200]),
    (True, [0.5, 0.75, 1.0], [480, 600, 900]),
]:
    best = None
    for step, limit in [(60, 0.5)] + [(step, limit) for step in steps for limit in limits]:
        e, rain, gained, lost, seconds = track(step, limit, repaired)
        best = e if best is None else best
        misplaced = abs(e / e.sum() - best / best.sum()).sum() / 2
        print(
            f"{'repaired' if repaired else 'as main':8} {step:5}  {limit!s:8} {e.sum() / rain:6.1%}"
            f" {misplaced:10.2%} {gained:10.4%} {lost:10.4%} {seconds:5.0f} s",
            flush=True,
        )
