"""Split a long run into periods that run at the same time, and add them up.

Tracking goes step by step, so one run can't be spread over time. But tracers can: water
that is tagged in January and water that is tagged in February don't know about each
other. So each period tags only its own water, and follows it for a while after the
tagging stops (the `tail`). The sum over the periods is the result of the whole run.

This is not free. A period of 30 days with a tail of 30 days takes twice the steps. And
it is not exact, for two reasons. What still is in the air at the end of the tail is not
followed any more; `leftover` says how much that is. And in cells where the tracked water
reaches its limit (all water in the cell), the parts can add up to more than the limit.
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from wam2layers.scale import clock
from wam2layers.scale.track import TOTALS, Results, Run, track


def split(run: Run, length: int, tail: int) -> list[Run]:
    """Periods in the order of calculation. Length and tail in seconds."""
    for name, value in (("length", length), ("tail", tail)):
        if value % run.output_every or value % run.timestep:
            raise ValueError(f"{name} should be a multiple of the output and time step")
    forward, dt = run.direction == "forward", run.timestep
    runs = []
    for begin in range(0, run.end - run.start, length):
        if forward:
            first = run.start + begin
            end = min(first + length, run.end)
            tagging = first, end - dt  # a step belongs to the moment where it starts
            start, end = first, min(end + tail, run.end)
        else:
            end = run.end - begin
            start = max(end - length, run.start)
            tagging = start + dt, end
            start = max(start - tail, run.start)
        tracers = [
            replace(t, start=max(t.start, tagging[0]), end=min(t.end, tagging[1]))
            for t in run.tracers
        ]
        if any(t.start <= t.end for t in tracers):
            runs.append(replace(run, start=start, end=end, tracers=tracers))
    return runs


def track_periods(store, run, folder, length, tail, workers, threads=1, log=print):
    """Run all periods, a few at a time. Can be started again after a crash.

    store: path of the two-layer data. On a cluster, `track` of each period can be a job
    of its own; `add_up` only needs their folders.
    """
    from wam2layers.scale.store import Store

    runs = split(run, length, tail)
    folder = Path(folder)
    folders = [folder / f"period-{i:04d}" for i in range(len(runs))]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, context) as pool:
        jobs = [
            pool.submit(_track, store, r, f, threads) for r, f in zip(runs, folders)
        ]
        for i, job in enumerate(jobs):
            log(f"period {i + 1}/{len(jobs)}: {job.result()}")
    return add_up(Store(store), run, runs, folders, folder / "sum")


def _track(store, run, folder, threads):
    last = []
    track(store, run, folder, log=last.append, threads=threads)
    return last[-1] if last else "was already done"


def add_up(store, run, runs, folders, target):
    """Sum of all periods as if it was one run. Returns results and the leftover."""
    run = replace(run, save_state=False)
    total = Results.create(target, store, run)
    parts = [Results(folder) for folder in folders]
    shape = (len(run.tracers), len(TOTALS[run.direction]), store.ny, store.nx)
    for time in total.times:
        sums = np.zeros(shape)
        for part in parts:
            if time in part.times:
                for k, name in enumerate(TOTALS[run.direction]):
                    if name:
                        field = part.group[name][part.number(time)]
                        if np.isnan(field).any():
                            when = clock.text(int(time), store.calendar)
                            raise ValueError(f"{part.folder} is not complete at {when}")
                        sums[:, k] += field
        total.write(time, sums, np.zeros((shape[0], 2, *shape[2:])))
    leftover = []
    last = run.end if run.direction == "forward" else run.start
    for part, r in zip(parts, runs):
        if (r.end if run.direction == "forward" else r.start) != last:
            _, water = part.last_checkpoint()
            leftover.append(water)
    return total, (sum(leftover) if leftover else np.zeros((shape[0], 2, *shape[2:])))
