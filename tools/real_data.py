"""Longer runs with real data on coarse grids (see tools/mirror.py for the downloads).

python tools/real_data.py tail     how long to follow each period? One year of ERA5 at
                                   5.6 degrees, every 6 hours, in periods of 30 days
python tools/real_data.py coarse   12 days of ERA5 at 1.5 degrees, every hour
python tools/real_data.py cmip     two members of HadGEM3 (historical, 1850), daily
"""

import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from wam2layers.scale import clock, grid, periods, sources, track
from wam2layers.scale.prepare import prepare
from wam2layers.scale.settings import mask
from wam2layers.scale.store import Store

BOXES = {
    "Europe": (-10, 36, 30, 60),
    "Amazon": (-75, -15, -50, 5),
    "West Africa": (-15, 5, 15, 17),
    "Siberia": (70, 52, 140, 72),
    "Fiji": (170, -25, -170, -10),
}
DAY = 86400


def quiet(*_):
    pass


def make_run(store, direction, timestep, start=None, end=None):
    start = int(store.times[0]) if start is None else start
    end = int(store.times[-1]) if end is None else end
    tracers = [track.Tracer(n, mask(b, store), start, end) for n, b in BOXES.items()]
    return track.Run(direction, start, end, timestep, DAY, tracers)


def tail():
    calendar = "proleptic_gregorian"
    path = Path("runs/era5-5p6deg.zarr")
    first, last = (
        clock.seconds(t, calendar) for t in ("2021-01-01", "2021-12-31T18:00")
    )
    t = time.time()
    store = prepare(
        path, sources.CloudERA5, ("data/era5-5p6deg", None, False), first, last, 4
    )
    print(f"two-layer data for a year: {time.time() - t:.0f} s")
    area = grid.cell_sizes(store.lat, store.lon)[0][:, None]
    for direction in ("backward", "forward"):
        folder = Path(f"runs/tail-{direction}")
        shutil.rmtree(folder, ignore_errors=True)
        run = make_run(store, direction, 1800, first, first + 360 * DAY)
        t = time.time()
        whole = track.track(store, run, folder / "whole", log=quiet, threads=1)
        name = "e_track" if direction == "backward" else "p_track_lower"
        into = track.TOTALS[direction][0]
        reference = whole.group[name][:].sum(0).astype("f8")
        tagged = (whole.group[into][:].sum(0).astype("f8") * area).sum((1, 2))
        print(f"{direction}: whole year at once {time.time() - t:.0f} s, one thread")
        print(
            f"  {'tail':>8}{'steps':>8}{'time':>7}  leftover per region (% of tagged);"
            "  largest difference in a cell (% of the maximum), summed over the year"
        )
        for days in (0, 5, 10, 15, 20, 30, 45, 60, 90, 360):
            t = time.time()
            total, left = periods.track_periods(
                path, run, folder / f"{days}", 30 * DAY, days * DAY, 6, log=quiet
            )
            steps = sum(
                r.end - r.start for r in periods.split(run, 30 * DAY, days * DAY)
            )
            leftover = (left * area).sum((1, 2, 3)) / tagged * 100
            out = total.group[name][:].sum(0).astype("f8")
            worst = np.abs(out - reference).max((1, 2)) / reference.max((1, 2)) * 100
            print(
                f"  {days:>5} d {steps / (run.end - run.start):>7.2f}{time.time() - t:>6.0f}s  "
                + " ".join(f"{x:8.4f}" for x in leftover)
                + "  | "
                + " ".join(f"{x:8.4f}" for x in worst),
                flush=True,
            )


def coarse():
    calendar = "proleptic_gregorian"
    path = Path("runs/era5-1p5deg.zarr")
    first, last = (
        clock.seconds(t, calendar) for t in ("2021-07-01", "2021-07-12T23:00")
    )
    t = time.time()
    store = prepare(path, sources.CloudERA5, ("data/era5-1p5deg",), first, last, 2)
    print(f"two-layer data: {time.time() - t:.0f} s")
    for direction in ("backward", "forward"):
        shutil.rmtree("runs/coarse", ignore_errors=True)
        results = track.track(
            store, make_run(store, direction, 1200), "runs/coarse", quiet
        )
        print(direction, results.timer)
        show_balance(results)


def show_balance(results):
    for i, name in enumerate(BOXES):
        b = results.balance(i)
        into = b[results.names[0]] + b["gains"]
        out = sum(v for k, v in b.items() if k not in (results.names[0], "gains"))
        parts = ", ".join(f"{k} {v / into:.1%}" for k, v in b.items())
        print(f"  {name}: {parts}; closes within {abs(out / into - 1):.0e}")


def cmip():
    t = time.time()
    with ProcessPoolExecutor(2) as pool:  # members don't know about each other
        for text in pool.map(member, ("r2i1p1f3", "r3i1p1f3")):
            print(text)
    print(f"two members: {time.time() - t:.0f} s")
    a, b = (
        track.Results(f"runs/cmip-{m}").group["e_track"][:].sum(0)
        for m in ("r2i1p1f3", "r3i1p1f3")
    )
    for i, name in enumerate(BOXES):
        r = np.corrcoef(a[i].ravel(), b[i].ravel())[0, 1]
        print(f"  {name}: correlation between the maps of the two members {r:.2f}")


def member(name):
    path = Path(f"runs/cmip-{name}.zarr")
    first = clock.seconds("1850-01-01T12:00", "360_day")
    last = first + 83 * DAY
    t = time.time()
    store = prepare(path, sources.CMIP, (f"data/cmip/{name}",), first, last, log=quiet)
    t1 = time.time()
    run = replace(make_run(store, "backward", 1200), end=last)
    results = track.track(store, run, f"runs/cmip-{name}", quiet, threads=1)
    tagged, used = (results.balance(0)[n] for n in ("tagged_precip", "e_track"))
    return (
        f"{name}: {store.n} days ({clock.text(first, '360_day')} to "
        f"{clock.text(last, '360_day')}, 360-day calendar) of {store.ny} x {store.nx} "
        f"cells; two-layer data {t1 - t:.0f} s, tracking {time.time() - t1:.0f} s; "
        f"Europe: {used / tagged:.0%} of the rain traced"
    )


if __name__ == "__main__":
    dict(tail=tail, coarse=coarse, cmip=cmip)[sys.argv[1]]()
