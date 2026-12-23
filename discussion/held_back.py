"""What can a check of the time step look at, with a limit of 0.8 or 1 on the wind?

    ../_shared/heavy.sh .venv/bin/python discussion/held_back.py runs/eiffel/config.yaml

Limited cells, and the part of the movement of tracked water that the limit takes away (an idea of
explorer simplify): over the whole run, and until the first output file (1 of the 14 days).
Compare with "misplaced" and "gained" in limit_scan.txt.
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from wind_limit import acts, flows

from wam2layers.tracking import run

original = yaml.safe_load(Path(sys.argv[1]).read_text())
folder = Path("runs/held_back")
folder.mkdir(parents=True, exist_ok=True)
step, seen = run.wherefrom.step, {}


def watch_step(tagged, storage, flows, dt, *args, **kwargs):
    share = np.divide(tagged, storage, out=np.zeros(storage.shape), where=storage > 0)
    seen["moved"].append((share * seen["wind"]).sum())
    seen["held"].append((share * seen["wind"] * (1 - seen["keep"])).sum())
    return step(tagged, storage, flows, dt, *args, **kwargs)


run.wherefrom.step = watch_step
print("step  limit  limited cells  held back  first day", flush=True)
for seconds in (480, 600, 720, 900, 1200):
    for limit in (0.5, 0.8, 1.0):
        limited = flows(limit)

        def horizontal_flows(fluxes, storage, sizes, config):
            _, dy, dx = sizes
            seen["wind"] = np.stack(
                [abs(fluxes[f"fx_{x}"]) * dy + abs(fluxes[f"fy_{x}"]) * dx for x in ("upper", "lower")]
            )
            x, y, seen["keep"] = limited(fluxes, storage, sizes, config)
            return x, y, seen["keep"]

        run.horizontal_flows = horizontal_flows
        acts.clear()
        seen.update(moved=[], held=[])
        config = folder / "config.yaml"
        options = {"timestep": seconds, "output_folder": str(folder / f"{seconds}-{limit}")}
        config.write_text(yaml.safe_dump(original | options))
        run.run_experiment(config)
        day = 86400 // seconds
        print(
            f"{seconds:4}  {limit:5} {np.mean(acts):14.2%}"
            f" {sum(seen['held']) / sum(seen['moved']):10.2%}"
            f" {sum(seen['held'][:day]) / sum(seen['moved'][:day]):10.2%}",
            flush=True,
        )
