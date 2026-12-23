"""For DISCUSSION.md: how much of 'unexplained water' comes from the wind limit of main?

python discussion/timestep.py <folder with config-eiffel.yaml and preprocessed_data>
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from linearwam import io, physics, run, track
from linearwam.physics import MAIN, Physics

os.chdir(sys.argv[1])
FIXED = MAIN._replace(units_bug=False)
TRANSPOSE = FIXED._replace(clip=False)
OPEN = Physics(close_balance=False, leak=False)


def misplaced(a, b):
    """The measure of right-answer: part of the source that has to move, in %."""
    return 50 * abs(a / a.sum() - b / b.sum()).sum()


def shares(result):
    area = np.asarray(result["grid"].area)
    source = np.asarray(result["totals"]["e_track"][0]) * area
    total = (np.asarray(result["totals"]["tagged_precip"][0]) * area).sum()
    unexplained = 0.0
    if "appear" in result["totals"]:
        unexplained = 100 * (np.asarray(result["totals"]["appear"][0]) * area).sum() / total
    return source, 100 * source.sum() / total, unexplained


def mismatch(config, scheme, back):
    """Backward compared with forward, for the two boxes of the demo, in %."""
    a = jnp.zeros((1, 121, 321), "f4").at[0, 30:60, 64:128].set(1)
    b = jnp.zeros((1, 121, 321), "f4").at[0, 40:90, 128:240].set(1)
    data, steps = run.load_period(config, config.tracking_start_date, config.tracking_end_date)
    steps = steps._replace(tagging=jnp.ones_like(steps.tagging))
    grid = jax.tree.map(lambda x: x.astype("f4"), physics.make_grid(*io.read_coordinates(config), dtype="f8"))
    args = jnp.zeros((1, 2, 121, 321), "f4"), data, steps, grid, float(config.timestep), scheme
    _, f = track.forward(args[0], a, *args[1:])
    _, r = back(args[0], b, *args[1:])
    forward = ((f["p_track_upper"] + f["p_track_lower"]) * b * grid.area).sum()
    return float((r["e_track"] * a * grid.area).sum() / forward - 1) * 100


print("step  scheme                          found  unexplained  misplaced against linear at 60 s")
finest = None
for dt in (60, 120, 240, 480, 1200):
    config = io.Config.from_yaml("config-eiffel.yaml", output_folder="/none", timestep=dt)
    for name, method, scheme in (
        ("linear, closed", "linear", Physics()),
        ("linear, open", "linear", OPEN),
        ("main backward, units right", "main", FIXED),
        ("main forward, transposed", "linear", TRANSPOSE),
    ):
        source, found, unexplained = shares(run.run(config, method, physics=scheme, write=False))
        finest = source if finest is None else finest
        print(f"{dt:5} {name:30} {found:6.1f} {unexplained:10.1f} {misplaced(source, finest):10.1f}", flush=True)
    if dt in (120, 240, 480):
        print(f"{dt:5} main, units right: backward/forward {mismatch(config, FIXED, track.backward):+.1f}%", flush=True)
config = io.Config.from_yaml("config-eiffel.yaml", output_folder="/none")
print("main itself, 480 s: backward/forward %+.1f%%" % mismatch(config, MAIN, track.backward))
a = shares(run.run(config, "main", write=False))[0]
for name, method, scheme in (("units right", "main", FIXED), ("units right, closed", "main", FIXED._replace(close_balance=True)), ("linear", "linear", Physics())):
    print(f"480 s, against main: {name:22} misplaced {misplaced(shares(run.run(config, method, physics=scheme, write=False))[0], a):.1f}%")

# At which hours are the corrections of the winds large?
data, _ = run.load_period(config, config.tracking_start_date, config.tracking_end_date)
grid = jax.tree.map(lambda x: x.astype("f4"), physics.make_grid(*io.read_coordinates(config), dtype="f8"))
steps = track.make_steps(336 * 60, 60, np.ones(336 * 60))  # of a minute; we use one per hour


@jax.jit
def rms(now):
    weather = track.weather_at(data, now)
    closed, open_ = (physics.prepare(weather, grid, 60.0, x) for x in (Physics(), OPEN))
    return [jnp.sqrt(jnp.mean((x.fy.sum(0)[2:-2, 2:-2]) ** 2)) for x in (closed._replace(fy=closed.fy - open_.fy), open_)]


size = np.array([[float(x) for x in rms(jax.tree.map(lambda x: x[60 * k + 30], steps))] for k in range(336)])
hourly = np.sqrt((size.reshape(14, 24, 2) ** 2).mean(0))
print("north-south correction / flux, per hour UTC (interval that starts then):")
print(" ".join(f"{h:02}:{100 * c / f:.0f}%" for h, (c, f) in enumerate(hourly)))
