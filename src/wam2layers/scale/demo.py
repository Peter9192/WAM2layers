"""The demo: python -m wam2layers.scale demo"""

import random
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from wam2layers.scale import clock, periods
from wam2layers.scale.example import Example
from wam2layers.scale.prepare import prepare
from wam2layers.scale.settings import mask
from wam2layers.scale.store import Store
from wam2layers.scale.track import Run, Tracer, track

GRID = dict(ny=91, nx=144, hours=6, days=60)
BOXES = {
    "Europe": (-10, 36, 30, 60),
    "Fiji, across the dateline": (170, -25, -170, -10),
    "Greenland": (-60, 60, -20, 84),
}


def make_run(store, output_every="1D", timestep=1200):
    start, end = int(store.times[0]), int(store.times[-1])
    tracers = [Tracer(n, mask(b, store), start, end) for n, b in BOXES.items()]
    every = clock.length(output_every)
    return Run("backward", start, end, timestep, every, tracers)


def same(a, b):
    """The same, to the last bit?"""
    return all(
        np.array_equal(a.group[name][:], b.group[name][:]) for name in a.names
    ) and np.array_equal(a.last_checkpoint()[1], b.last_checkpoint()[1])


def killed(code, seconds, at_most=5):
    """Run code in a new process again and again, and kill it (SIGKILL, so it can't
    clean up) at a random moment, until it finishes. Returns the number of kills."""
    for kills in range(at_most + 1):
        process = subprocess.Popen([sys.executable, "-W", "ignore", "-c", code])
        try:
            # the last time it may finish, also on a slow computer
            process.wait(random.uniform(*seconds) if kills < at_most else None)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGKILL)
            process.wait()
            continue
        if process.returncode:
            raise RuntimeError("the run failed")
        return kills


def main(folder):
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    print(f"Made-up weather on a globe, {GRID['days']} days, calendar with 30 February")
    t = time.time()
    path = folder / "two_layers.zarr"
    store = prepare(path, Example, tuple(GRID.values()), workers=2)
    run = make_run(store)
    print(f"  two-layer data: {time.time() - t:.1f} s (including compiling)\n")

    print(f"Track backward from {len(BOXES)} regions at once")
    whole = track(store, run, folder / "whole", log=lambda line: None)
    print(f"  {whole.timer}")
    for i, name in enumerate(BOXES):
        b = whole.balance(i)
        rest = b["tagged_precip"] + b["gains"] - b["losses"] - b["e_track"]
        rest = (rest - b["still in the air"]) / b["tagged_precip"]
        print(
            f"  {name}: {b['e_track'] / b['tagged_precip']:.1%} of the rain traced to its "
            f"source, water balance closes within {abs(rest):.0e}"
        )

    print("\nThe same run, killed at random moments and started again")
    code = (
        "from wam2layers.scale import demo, track, store; "
        f"s = store.Store({str(path)!r}); "
        f"track.track(s, demo.make_run(s), {str(folder / 'killed')!r}, "
        "log=lambda line: None)"
    )
    # one run takes about as long as `whole`, plus a second or two to start
    kills = killed(code, (1.5, 3.5))
    crashed = track(store, run, folder / "killed", log=lambda line: None)
    print(
        f"  killed {kills} times; same result to the last bit: {same(whole, crashed)}"
    )
    print(f"  missing or damaged files: {crashed.problems() or 'none'}")

    print(
        "\nThe same run in periods of 15 days, two at a time, each with a tail of 15 days"
    )
    day = 86400
    total, leftover = periods.track_periods(
        path, run, folder / "periods", 15 * day, 15 * day, 2, log=lambda line: None
    )
    a, b = whole.group["e_track"][:], total.group["e_track"][:]
    print(
        f"  sum of the periods / whole run: {b.sum() / a.sum():.4%} of the traced water; "
        f"largest difference {np.abs(a - b).max() / a.max():.1e} of the maximum"
    )

    print("\nA lost file is noticed")
    store = Store(path)
    store.file(3).unlink()
    try:
        track(store, run, folder / "lost", log=lambda line: None)
        print("  NOT NOTICED")
    except Exception as error:
        print(f"  {type(error).__name__}: {error}")
    figure(whole, folder / "demo.png")


def figure(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = results.to_xarray()
    total = ds.e_track.sum("time").load()
    fig, axes = plt.subplots(len(BOXES), 1, figsize=(7, 10), layout="constrained")
    for ax, (name, box) in zip(axes, BOXES.items()):
        field = total.sel(tracer=name)
        image = ax.pcolormesh(ds.longitude, ds.latitude, field, cmap="Blues")
        west, south, east, north = box
        for w, e in [(west, east)] if west < east else [(west, 180), (-180, east)]:
            ax.plot([w, e, e, w, w], [south, south, north, north, south], "k", lw=1)
        ax.set(title=f"Where the rain in the box evaporated: {name}", ylabel="latitude")
        fig.colorbar(image, ax=ax, label="mm")
    axes[-1].set_xlabel("longitude")
    fig.savefig(path, dpi=100)
    print(f"\nFigure: {path}")
