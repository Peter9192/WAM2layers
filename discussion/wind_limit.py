"""Is it the time step, or the limit on the wind, that puts water in the wrong place?

    ../_shared/heavy.sh .venv/bin/python discussion/wind_limit.py runs/eiffel/config.yaml
    .venv/bin/python discussion/wind_limit.py tests/test_data/config_rhine.yaml <preprocessed data>

Tracks with several time steps and three limits on the horizontal flow, and compares with
steps of 60 s, for which no limit acts. Everything else is as in `main`. Takes some minutes.
"""

import sys
import time
from pathlib import Path

import numpy as np
import wherefrom
import xarray as xr
import yaml

from wam2layers.tracking import run
from wam2layers.tracking.grid import cell_sizes


acts = []


def flows(part):
    """`main` has part = 1/2: |x| + |y| moves at most half of the water in a cell per step.

    part = None: limit what flows out of a cell, at the four sides, to all the water in it.
    """

    def horizontal_flows(fluxes, storage, sizes, config):
        _, dy, dx = sizes
        x = np.stack([fluxes["fx_upper"], fluxes["fx_lower"]]) * dy
        y = np.stack([fluxes["fy_upper"], fluxes["fy_lower"]]) * -dx
        most = storage / config.timestep
        if part:
            total = np.abs(x) + np.abs(y)
            keep = np.minimum(1, part * most / np.maximum(total, 1e-30))
            acts.append((keep < 1).mean())
            return *wherefrom.to_faces(x * keep, y * keep), keep
        sign = -1 if config.tracking_direction == "backward" else 1
        x, y = (sign * face for face in wherefrom.to_faces(x, y))
        out = np.maximum(x[..., 1:], 0) - np.minimum(x[..., :-1], 0)
        out += np.maximum(y[..., 1:, :], 0) - np.minimum(y[..., :-1, :], 0)
        keep = np.minimum(1, most / np.maximum(out, 1e-30))
        acts.append((keep < 1).mean())
        x[..., 1:-1] *= np.where(x[..., 1:-1] > 0, keep[..., :-1], keep[..., 1:])
        y[..., 1:-1, :] *= np.where(y[..., 1:-1, :] > 0, keep[..., :-1, :], keep[..., 1:, :])
        return sign * x, sign * y, keep

    return horizontal_flows


if __name__ == "__main__":
    original = yaml.safe_load(Path(sys.argv[1]).read_text())
    if len(sys.argv) > 2:
        original["preprocessed_data_folder"] = sys.argv[2]
    found, tagged = ["e_track"], "tagged_precip"
    if original["tracking_direction"] == "forward":
        found, tagged = ["p_track_upper", "p_track_lower"], "tagged_evap"
    folder = Path("runs/wind_limit") / Path(sys.argv[1]).stem
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    print("step  limit     acts in        found   gained  misplaced  largest difference   time", flush=True)
    for step, name, part in [
        (60, "1/2", 0.5),
        (240, "1/2", 0.5),
        (480, "1/2", 0.5),
        (480, "1", 1.0),
        (480, "outflow", None),
        (600, "1/2", 0.5),
        (600, "1", 1.0),
        (600, "outflow", None),
        (1200, "1/2", 0.5),
        (1200, "1", 1.0),
        (1200, "outflow", None),
    ]:
        acts.clear()
        output = folder / f"{step}-{name.replace('/', '_')}"
        config = folder / "config.yaml"
        config.write_text(yaml.safe_dump(original | {"timestep": step, "output_folder": str(output)}))
        run.horizontal_flows = flows(part)
        start = time.time()
        run.run_experiment(config)
        seconds = time.time() - start
        with xr.open_mfdataset(str(output / "*.nc")) as ds:
            total = ds[[*found, tagged, "gains"]].sum("time").load()
        area = cell_sizes(total)[0]
        e = sum(total[name].values for name in found) * area
        water = (total[tagged].values * area).sum()
        gains = (total.gains.values * area).sum()
        results[step, name] = e
        best = results[60, "1/2"]
        print(
            f"{step:4}  {name:8} {np.mean(acts):7.2%} {e.sum() / water:13.1%} {gains / water:7.2%}"
            f" {abs(e / e.sum() - best / best.sum()).sum() / 2:10.2%}"
            f" {abs(e - best).max() / best.max():19.1%} {seconds:6.0f} s",
            flush=True,
        )
