"""Eiffel (14 days, 0.25 degrees) with this package, and why it differs from the old one.

    python scripts/against_base.py <case folder> <old output folder> [name=folder ...]

The case folder has preprocessed_data and region-eiffel.nc. The habits of the old package are
put back one line at a time, so that each difference has a cause. Each run takes about a
minute, and 2 GB.
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam

exam = sys.modules["wam2layers.exam"]  # wam.exam is the function
HABITS = {
    "water that appears is like the rest": [
        ("moves", "carry(moves.reverse, chance, tag)", "carry(moves.reverse, ratio(chance * moves.after[..., None], (moves.after - moves.appeared)[..., None]), tag)"),
        ("moves", "earlier = ratio(cells, moves.kept[..., None])", "earlier = ratio(cells, moves.before[..., None])"),
        ("moves", 'books["appeared"] +=', 'books["appeared"] += 0 *'),
        ("moves", 'books["vanished"] +=', 'books["vanished"] += 0 *'),
    ],
    "rain and evaporation half an hour late": [
        ("flow", "fall, rise = rain * dt, evaporation * dt", 'fall, rise = (dt * self.area * (self.forcing[n].values[i] * (1 - middle) + self.forcing[n].values[i + 1] * middle) for n in ("rain", "evaporation"))'),
    ],
    "what enters the outer cells is lost": [
        ("flow", "state = follow(step, state, here, now)", "state = follow(step, state, here, now)\n                state[:, [0, -1]] = state[:, :, [0, -1]] = 0"),
    ],
    "exchange at most a quarter of a layer": [
        ("moves", "net = np.clip(net, -room, room)", "net = np.clip(net, -room / 4, room / 4)"),
    ],
    "rain by the mean water": [
        ("moves", "held = np.minimum(before, after)", "held = (before + after) / 2"),
    ],
    "rest of a column by the water at the end": [
        ("moves", "need -= mean * ratio(need.sum(0), mean.sum(0))", "need -= after * ratio(need.sum(0), after.sum(0))"),
    ],
    "smaller earth for the winds": [
        ("flow", "/ 2 * self._east_side", "/ 2 * self._east_side * 0.99905"),
        ("flow", "/ 2 * self._south_side", "/ 2 * self._south_side * 0.99905"),
    ],
    "wind limit of version 3 (compare with main)": [
        ("flow", "        if self.wraps:\n", "        wind = abs(east) * self._east_side + abs(north) * self._south_side[1:]\n        limit = np.minimum(1, water * self.area / 2 / np.maximum(480 * wind, 1e-9))\n        east, north = east * limit, north * limit\n        if self.wraps:\n"),
    ],
}  # fmt: skip


def old(folder):
    """The evaporation that became the tagged rain, and that rain, from old output files."""
    files = [xr.open_dataset(f) for f in sorted(Path(folder).glob("backtrack_*.nc"))]
    names = "e_track", "tagged_precip"
    return [
        sum(np.nan_to_num(f[n].values).reshape(-1, 121, 321).sum(0) for f in files)
        for n in names
    ]


def main(case, *others):
    case = Path(case)
    forcing = wam.open_forcing(str(case / "preprocessed_data/*.nc"))
    rain = wam.region(next(case.glob("region*.nc")), forcing) * wam.during(
        forcing, "2021-07-13"
    )
    olds = {f.split("=")[0]: old(f.split("=")[1]) for f in others}

    def run(name, habits, longest_step=480):
        lines = [exam.Mistake("", *line) for habit in habits for line in HABITS[habit]]
        start = time.perf_counter()
        output = exam.copy(*lines).track(forcing, rain=rain, longest_step=longest_step)
        seconds = time.perf_counter() - start
        kg, found = wam.budget(output), (output.found * output.area).values
        parts = {
            n: float(kg[n] / kg.tagged)
            for n in ("found", "edge", "in_air", "unexplained")
        }
        print(f"{name:55}", *(f"{n} {x:6.2%}" for n, x in parts.items()), end=" ")
        for n, (e, p) in olds.items():
            e, p = e * output.area.values, p * output.area.values
            print(
                f"| {n}: misplaced {wam.misplaced(found, e):.2%}, found x {found.sum() / e.sum():.4f}, "
                f"tagged x {float(kg.tagged) / p.sum():.4f}",
                end=" ",
            )
        print(
            f"| {seconds:.0f} s, {output.steps} steps, held back {output.held_back:.0e}",
            flush=True,
        )
        return found

    for name, (e, p) in olds.items():
        area = wam.Flow(forcing.isel(time=slice(0, 2))).area
        print(f"{name}: found {(e * area).sum() / (p * area).sum():.2%}")
    done = []
    run("as it is", done)
    for habit in HABITS:
        if habit.startswith("wind limit"):
            run("(the same with steps of at most 240 s)", done, 240)
        done.append(habit)
        run("+ " + habit, done)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main(*sys.argv[1:])
