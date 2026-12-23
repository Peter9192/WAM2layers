"""Measurements for the report. Run each through heavy.sh, with nothing else running.

    python tools/measure.py step        time of a step, for several grids and threads
    python tools/measure.py regions     1 to 50 regions at once
    python tools/measure.py processes   several runs next to each other
    python tools/measure.py month       a month at 0.25 degrees
    python tools/measure.py prepare     global two-layer data with 1 to 6 workers

`step` uses made-up weather. The others need runs/arco/two_layers.zarr or data/arco.
"""

import multiprocessing
import resource
import shutil
import sys
import time
from pathlib import Path

import numba
import numpy as np

from wam2layers.scale import clock, grid, kernel, sources, track
from wam2layers.scale.example import Example
from wam2layers.scale.layers import two_layers
from wam2layers.scale.prepare import prepare
from wam2layers.scale.settings import mask
from wam2layers.scale.store import Store

ARCO = Path("runs/arco/two_layers.zarr")


def step():
    """Milliseconds per step for winds and for one tracer."""
    print(
        f"{'grid':>12}{'cells':>10}{'threads':>9}{'winds':>9}{'tracer':>9}{'ns/cell':>9}"
    )
    for ny, nx in [
        (32, 64),
        (145, 192),
        (181, 360),
        (361, 720),
        (721, 1440),
        (1441, 2880),
    ]:
        source = Example(ny, nx, 1, 1)
        before, after = (two_layers(source.read(i), source.boundary) for i in (0, 1))
        area, dx, dy = grid.cell_sizes(source.lat, source.lon)
        box = np.zeros((ny, nx), "f4")
        box[ny // 4 : ny // 3, nx // 2 : nx // 2 + nx // 10] = 1
        for threads in (1, 2, 4, 8, 16):
            numba.set_num_threads(threads)
            work = kernel.Work(ny, nx)
            water, totals = np.zeros((2, ny, nx)), np.zeros((5, ny, nx))
            best = [9, 9]
            for n in range(max(8, min(500, 10_000_000 // (ny * nx)))):
                t0 = time.perf_counter()
                around = [(before, after, w) for w in (0.1, 0.15, 0.2)]
                kernel.winds(work, *around, area, dx, dy, 480, 3, -1, True, False)
                t1 = time.perf_counter()
                kernel.move(work, water, totals, box, area, 480, 3, -1, True)
                t2 = time.perf_counter()
                best = [min(best[0], t1 - t0), min(best[1], t2 - t1)]
            print(
                f"{f'{ny}x{nx}':>12}{ny * nx:>10}{threads:>9}{best[0] * 1e3:>9.2f}"
                f"{best[1] * 1e3:>9.2f}{sum(best) / ny / nx * 1e9:>9.1f}",
                flush=True,
            )


def global_run(store, n=1):
    """All 12 hours, for n regions of 10 by 10 degrees."""
    start, end = int(store.times[0]), int(store.times[-1])
    tracers = []
    for i in range(n):
        west, south = -180 + 36 * (i % 10), -60 + 24 * (i // 10)
        box = (west, south, west + 10, south + 10)
        tracers.append(track.Tracer(str(i), mask(box, store), start, end))
    return track.Run("backward", start, end, 480, 6 * 3600, tracers)


def one_run(folder, n, threads):
    store = Store(ARCO)
    shutil.rmtree(folder, ignore_errors=True)
    t = time.perf_counter()
    results = track.track(
        store, global_run(store, n), folder, lambda _: None, 1, threads
    )
    seconds = time.perf_counter() - t
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # peak
    return seconds, str(results.timer), memory


def regions():
    one_run("runs/measure", 1, 4)  # compile
    for n in (1, 5, 10, 25, 50):
        seconds, timer, memory = one_run("runs/measure", n, 4)
        print(f"{n:3} regions: {seconds:6.1f} s, {memory:.2f} GB; {timer}", flush=True)


def processes():
    one_run("runs/measure", 1, 1)
    context = multiprocessing.get_context("spawn")
    for n in (1, 2, 4, 8):
        with context.Pool(n) as pool:
            pool.starmap(
                one_run, [(f"runs/measure-{i}", 1, 1) for i in range(n)]
            )  # warm
            out = pool.starmap(one_run, [(f"runs/measure-{i}", 1, 1) for i in range(n)])
        slowest, memory = max(o[0] for o in out), sum(o[2] for o in out)
        print(
            f"{n:3} runs: {slowest:5.1f} s for 90 steps, {n * 90 / slowest:6.1f} steps/s "
            f"in total, {memory:.1f} GB together; {out[0][1]}",
            flush=True,
        )
    for path in Path("runs").glob("measure*"):
        shutil.rmtree(path)


def month():
    """30 days in one go: the same 12 hours again and again (links to the same files), to
    see if a long run is as fast per step as a short one."""
    import os

    short, path = Store(ARCO), Path("runs/month.zarr")
    shutil.rmtree(path, ignore_errors=True)
    times = short.start + short.step * np.arange(30 * 24 + 1)
    store = Store.create(path, short.lat, short.lon, times, short.calendar)
    for i in range(store.n):
        store.file(i).parent.mkdir(parents=True)
        os.link(short.file(i % 12), store.file(i))
    for n in (1, 10):
        run = global_run(store, n)
        run.output_every = 86400
        shutil.rmtree("runs/measure", ignore_errors=True)
        t = time.perf_counter()
        results = track.track(store, run, "runs/measure", lambda _: None)
        seconds = time.perf_counter() - t
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        size = sum(f.stat().st_size for f in Path("runs/measure").rglob("*")) / 1e6
        print(
            f"{n} region(s): {seconds:.0f} s for 5400 steps, {seconds / 5.4:.1f} ms per "
            f"step, {memory:.2f} GB, {size / 30:.1f} MB per day; {results.timer}",
            flush=True,
        )
    shutil.rmtree(path)


def prepare_global():
    levels = [100, 200, 300, 400, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875]
    levels += [900, 925, 950, 975, 1000]
    calendar = "proleptic_gregorian"
    first, last = (clock.seconds(f"2021-07-14T{h}:00", calendar) for h in ("00", "12"))
    for workers in (1, 2, 4):
        shutil.rmtree(ARCO, ignore_errors=True)
        ARCO.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        prepare(ARCO, sources.CloudERA5, ("data/arco", levels), first, last, workers)
        print(
            f"{workers} workers: {(time.perf_counter() - t) / 13:.2f} s per time",
            flush=True,
        )


if __name__ == "__main__":
    commands = dict(
        step=step,
        month=month,
        regions=regions,
        processes=processes,
        prepare=prepare_global,
    )
    commands[sys.argv[1]]()
