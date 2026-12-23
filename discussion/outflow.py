"""Which part of the water in a cell leaves it in one step? Above 1, the model may create water.

    ../_shared/heavy.sh .venv/bin/python discussion/outflow.py runs/eiffel/config.yaml

Eiffel, one step per 3 hours, for limits 1/2 and 1. Percentage of the cells (both layers) where more
than all water leaves: through the sides only, and with evaporation, vertical flux and mixing.
"""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import wherefrom
from wind_limit import flows

from wam2layers.config import Config
from wam2layers.tracking.grid import cell_sizes
from wam2layers.tracking.io import load_grid, open_fluxes, open_states
from wam2layers.tracking.run import add_vertical_flows

config = Config.from_yaml(sys.argv[1])
print("step  limit  sides > 1  all > 1  largest", flush=True)
for config.timestep in (480, 600, 900, 1200):
    dt = pd.Timedelta(seconds=config.timestep)
    for limit in (0.5, 1.0):
        sides, everything = [], []
        with open_states(config) as states, open_fluxes(config) as fluxes:
            sizes = cell_sizes(load_grid(config))
            t1 = config.tracking_end_date
            while t1 - dt >= config.tracking_start_date:
                now, after = states(t1) * sizes[0], states(t1 - dt) * sizes[0]
                between = fluxes(t1 - dt / 2)
                x, y, _ = flows(limit)(between, now, sizes, config)
                flow = add_vertical_flows(x, y, between, now, after, sizes[0], config).reversed()
                only = replace(flow, z=None, entering=0.0, leaving=0.0)
                inner = np.s_[:, 1:-1, 1:-1]
                sides.append(wherefrom.courant_number(now, only, config.timestep)[inner])
                everything.append(
                    wherefrom.courant_number(now, flow, config.timestep, config.kvf)[inner]
                )
                t1 -= pd.Timedelta(hours=3)
        print(
            f"{config.timestep:4}  {limit:5} {np.mean(np.array(sides) > 1):10.3%}"
            f" {np.mean(np.array(everything) > 1):8.3%} {np.max(everything):8.1f}",
            flush=True,
        )
