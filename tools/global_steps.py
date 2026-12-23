"""Which time step do the rules of `researcher` and `right-answer` give on the globe?

Needs one time of ARCO-ERA5 (0.36 GB):
    python tools/mirror.py arco data/arco 2021-07-14T05 2021-07-14T05
    python tools/global_steps.py

researcher (track.py, best_timestep): at most half of the water goes through a cell in a step,
except in 0.1% of the cells. right-answer (numerics/scheme.py, substeps_needed): at most 95%
of the water leaves any cell in a substep, and the same number of substeps for all cells.
One moment only; both rules are written out again here for a single state.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
from global_checks import LEVELS  # noqa: E402

from wam2layers.scale import clock, grid, sources  # noqa: E402
from wam2layers.scale.kernel import FX, FY, S  # noqa: E402
from wam2layers.scale.layers import two_layers  # noqa: E402

source = sources.CloudERA5("data/arco", LEVELS)
time = clock.seconds("2021-07-14T05:00", "proleptic_gregorian")
raw = source.read(int(np.flatnonzero(source.times == time)[0]))
fields = two_layers(raw, (0.72878581, 7438.803223)).astype("f8")
area, dx, dy = grid.cell_sizes(source.lat, source.lon)
assert 10 < fields[S : S + 2].sum(0).mean() < 40  # mean over the grid, mm
water = fields[S : S + 2] * area[:, None]
fx = fields[FX : FX + 2] * dy
fy = fields[FY : FY + 2] * dx[:, None]

through = (abs(fx) + abs(fy)) / water  # part of the water, per second
east = 0.5 * (fx + np.roll(fx, -1, -1))  # through the eastern face
north = np.zeros((2, fy.shape[1] + 1, fy.shape[2]))
north[:, 1:-1] = 0.5 * (fy[:, 1:] + fy[:, :-1])
leaves = np.maximum(east, 0) - np.minimum(np.roll(east, 1, -1), 0)
leaves += np.maximum(north[:, :-1], 0) - np.minimum(north[:, 1:], 0)
leaves /= water

lat = abs(source.lat)
print(f"{'cells':>14}{'researcher':>12}{'right-answer':>14}   longest step in s")
for name, rows in [
    ("whole globe", lat <= 90),
    ("80S-80N", lat <= 80),
    ("60S-60N", lat <= 60),
    ("30-60 N and S", (lat >= 30) & (lat <= 60)),
    ("35-60 N", (source.lat >= 35) & (source.lat <= 60)),
]:
    half = 0.5 / np.quantile(through[:, rows], 0.999)
    print(f"{name:>14}{half:>12.0f}{0.95 / leaves[:, rows].max():>14.1f}")
limited = through * 240 > 0.5
print("240 s, part of the cells above half:")
for low, high in ((75, 90), (60, 75), (30, 60), (0, 30)):
    print(f"  {low}-{high}: {limited[:, (lat >= low) & (lat <= high)].mean():.1%}")
