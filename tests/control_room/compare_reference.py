"""Run a case in the browser, and write normal output files to compare with the Python model.

    python tests/control_room/compare_reference.py <config.yaml> <folder for the output>
                                                   [--fix] [--reference <folder>]

The files have the same names and content as those of `wam2layers track`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from browser import open_browser, run_model, serve

parser = argparse.ArgumentParser()
parser.add_argument("config", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--fix", action="store_true", help="correct the vertical flux")
parser.add_argument("--reference", type=Path, help="folder with the output of Python")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

with serve(args.config) as (server, url), open_browser() as browser:
    (case,) = server.RequestHandlerClass.keywords["cases"].values()
    config = case.config
    # Output times, like in the Python model
    count = int(
        (config.tracking_end_date - config.tracking_start_date).total_seconds()
        // config.timestep
    )
    sign = -1 if config.tracking_direction == "backward" else 1
    first = case._seconds(
        config.tracking_end_date if sign < 0 else config.tracking_start_date
    )
    every = pd.Timedelta(config.output_frequency).total_seconds()
    midnight = case.times[0].hour * 3600 + case.times[0].minute * 60
    times = {k: first + sign * k * config.timestep for k in range(1, count + 1)}
    steps = [k for k, t in times.items() if (t + midnight) % every == 0 or k == count]

    page = browser.new_page()
    timed = run_model(page, url, case.id, correctFz=args.fix)
    print(
        f"{count} steps, input {timed['loading']:.2f} s, stepping {timed['stepping']:.2f} s"
    )
    result = run_model(page, url, case.id, steps, flush=True, correctFz=args.fix)

worst = {}
for step, state in zip(steps, result["states"]):
    name, content = case.to_netcdf(state, times[step])
    (args.output / name).write_bytes(content)
    if args.reference and (args.reference / name).exists():
        with (
            xr.open_dataset(args.reference / name) as ref,
            xr.open_dataset(args.output / name) as new,
        ):
            for var in ref.data_vars:
                if ref[var].dtype.kind == "f" and "bnds" not in var:
                    a, b = ref[var].values.astype("f8"), new[var].values.astype("f8")
                    worst.setdefault(var, []).append(
                        (np.abs(a - b).max(), np.abs(a).max(), a.sum(), b.sum())
                    )
for var, rows in worst.items():
    diff, scale, a, b = np.array(rows).T
    size = scale.max() or 1
    print(
        f"{var:24} {len(rows)} files, max |diff| / max {diff.max() / size:.1e}, sum {a.sum():.6g} and {b.sum():.6g}"
    )
