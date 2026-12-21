"""Step moist10 back from 11 July for a day; find which term makes tracked moisture negative."""

import numpy as np

from wam2layers.config import Config
from wam2layers.tracking import core
from wam2layers.tracking.simulation import Simulation

config = Config.from_yaml("<scratch>/layers/moist10/config.yaml")
config.output_folder = config.output_folder.parent.parent / "diag" / "out"
config.tracking_end_date = config.tracking_end_date.replace(day=11)
config.restart = True

records = []
original_move = core.move


def move(
    s_track, s_start, s_end, fx, fy, fz, source, sink, grid, dt, kvf, scheme="upwind"
):
    fraction = np.minimum(s_track / np.where(s_start > 0, s_start, np.inf), 1.0)
    horizontal = dt * core.horizontal_advection(fraction, fx, fy) / grid.area
    below, above = fraction[:-1], fraction[1:]
    down = core.vertical_advection(fz, below, above) + core.vertical_dispersion(
        fz, below, above, kvf
    )
    vertical = dt * core.vertical_convergence(down)
    sinkterm = dt * sink * fraction
    after = s_track + horizontal + vertical + dt * source - sinkterm
    neg = np.minimum(after, 0)
    if neg.sum() < 0:
        rec = {
            "neg_per_layer": -neg.sum(axis=(1, 2)),
            # what each term contributes where the result is negative
            "h": np.where(neg < 0, horizontal, 0).sum(axis=(1, 2)),
            "v": np.where(neg < 0, vertical, 0).sum(axis=(1, 2)),
            "sink": -np.where(neg < 0, sinkterm, 0).sum(axis=(1, 2)),
            "start": np.where(neg < 0, s_track, 0).sum(axis=(1, 2)),
            "frac_gt": (np.where(neg < 0, fraction, 0) > 0.99).sum(axis=(1, 2)),
        }
        records.append(rec)
    return original_move(
        s_track, s_start, s_end, fx, fy, fz, source, sink, grid, dt, kvf, scheme
    )


core.move = move
sim = Simulation(config)
while sim.time > sim.end.replace(day=10) and not sim.finished:
    sim.step()
keys = ["neg_per_layer", "start", "h", "v", "sink"]
total = {k: sum(r[k] for r in records) for k in keys}
np.set_printoptions(precision=1, suppress=True, linewidth=150)
for k in keys:
    print(f"{k:>14}", total[k])
print("steps with negatives", len(records))
