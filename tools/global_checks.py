"""Checks on the global grid of 0.25 degrees (needs runs/arco/two_layers.zarr, data/arco).

python tools/global_checks.py bitwise   threads, one or many regions
python tools/global_checks.py crash     kill preparing and tracking, compare every bit
python tools/global_checks.py timestep  how many cells reach the limit of the flux
python tools/global_checks.py bits      rounding the two-layer data to save space
"""

import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent))
from measure import ARCO, global_run  # noqa: E402

from wam2layers.scale import clock, sources, track  # noqa: E402
from wam2layers.scale.demo import same  # noqa: E402
from wam2layers.scale.prepare import prepare  # noqa: E402
from wam2layers.scale.store import Store  # noqa: E402

LEVELS = [100, 200, 300, 400, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875]
LEVELS += [900, 925, 950, 975, 1000]


def quiet(*_):
    pass


def fresh(name):
    path = Path("runs/checks") / name
    shutil.rmtree(path, ignore_errors=True)
    return path


def bitwise():
    store = Store(ARCO)
    five = track.track(store, global_run(store, 5), fresh("five"), quiet, threads=4)
    for threads in (1, 3, 16):
        other = track.track(
            store, global_run(store, 5), fresh("other"), quiet, threads=threads
        )
        print(f"4 or {threads} threads, the same to the last bit: {same(five, other)}")
    one = track.track(store, global_run(store, 1), fresh("one"), quiet)
    equal = all(
        np.array_equal(one.group[n][:, 0], five.group[n][:, 0]) for n in one.names
    )
    print(f"first region alone or with four others, the same to the last bit: {equal}")


def do_prepare(path, workers=2):
    first, last = (
        clock.seconds(f"2021-07-14T{h}:00", "proleptic_gregorian") for h in ("00", "12")
    )
    return prepare(
        path, sources.CloudERA5, ("data/arco", LEVELS), first, last, workers, log=quiet
    )


def kill_until_done(command, seconds):
    """Start, kill the process and its workers at a random moment, start again, ..."""
    kills = 0
    while True:
        process = subprocess.Popen(
            [sys.executable, "-W", "ignore", __file__, *command], start_new_session=True
        )
        try:
            process.wait(random.uniform(*seconds))
        except subprocess.TimeoutExpired:
            import os

            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            kills += 1
            continue
        assert process.returncode == 0
        return kills


def crash():
    path = fresh("killed.zarr")
    kills = kill_until_done(["do_prepare", str(path)], (3.0, 6.0))
    a, b = Store(ARCO), Store(path)
    files = [
        (a.file(i).read_bytes(), b.file(i).read_bytes()) for i in range(a.n_pieces)
    ]
    left = len(list(path.rglob("*.partial")))
    print(
        f"preparing: killed {kills} times; {len(files)} files, all the same: "
        f"{all(x == y for x, y in files)}; {left} unfinished files left behind"
    )
    store = Store(ARCO)
    run = one_hour_output(store)
    whole = track.track(store, run, fresh("whole"), quiet)
    folder = fresh("killed")
    kills = kill_until_done(["do_track", str(folder)], (2.0, 4.0))
    killed = track.track(store, run, folder, quiet)
    print(
        f"tracking: killed {kills} times; same to the last bit: {same(whole, killed)}; "
        f"missing or damaged: {killed.problems() or 'none'}"
    )


def one_hour_output(store):
    from dataclasses import replace

    return replace(global_run(store, 5), output_every=1440)


def do_track(folder):
    store = Store(ARCO)
    track.track(store, one_hour_output(store), folder, quiet)


def bits():
    store = Store(ARCO)
    run = global_run(store, 5)
    exact = track.track(store, run, fresh("exact"), quiet).group["e_track"][:].sum(0)
    raw = store.data[:]
    size = (
        lambda s: sum(s.file(i).stat().st_size for i in range(s.n_pieces)) / s.n / 1e6
    )  # noqa: E731
    print(f"all bits: {size(store):.1f} MB per time")
    for keep in (15, 12, 10, 8, 6):
        other = Store.create(
            fresh("bits.zarr"),
            store.lat,
            store.lon,
            store.times,
            store.calendar,
            None,
            keep,
        )
        for i in range(store.n):
            other.write(i, raw[i : i + 1])
        out = track.track(other, run, fresh("bits"), quiet).group["e_track"][:].sum(0)
        worst = np.abs(out - exact).max((1, 2)) / exact.max((1, 2))
        total = np.abs(out.sum((1, 2)) / exact.sum((1, 2)) - 1)
        print(
            f"{keep:2} bits: {size(other):5.1f} MB per time; largest difference in e_track "
            f"{worst.max():.0e} of the maximum, in the sum {total.max():.0e}",
            flush=True,
        )


def timestep():
    """Where are the horizontal fluxes limited, and does it matter?"""
    from dataclasses import replace

    from wam2layers.scale import grid, kernel

    store = Store(ARCO)
    area, dx, dy = grid.cell_sizes(store.lat, store.lon)
    before, after = store.read(5), store.read(6)
    print("part of the cells (both layers) where the horizontal flux is limited")
    print(f"{'step':>7}{'90-75':>8}{'75-60':>8}{'60-30':>8}{'30-0':>8}")
    for dt in (480, 240, 120, 60):
        work = kernel.Work(store.ny, store.nx)
        around = [(before, after, 0.5)] * 3
        kernel.winds(work, *around, area, dx, dy, dt, 3, -1, True, False)
        free = 0.5 * (before[:2] + after[:2]) * dy
        limited = np.abs(work.fx[..., 1:-1]) < np.abs(free) * 0.9999
        row = [
            limited[:, (np.abs(store.lat) >= low) & (np.abs(store.lat) <= high)].mean()
            for low, high in ((75, 90), (60, 75), (30, 60), (0, 30))
        ]
        print(f"{dt:>5} s" + "".join(f"{x:8.1%}" for x in row), flush=True)
    maps = {}
    for dt in (480, 240, 120, 60):
        run = replace(global_run(store, 10), timestep=dt)
        results = track.track(store, run, fresh("dt"), quiet)
        maps[dt] = results.group["e_track"][:].sum(0).astype("f8")
        print(f"{dt} s: {results.timer}", flush=True)
    for dt in (480, 240, 120):
        a, b = maps[dt], maps[60]
        worst = np.abs(a - b).max((1, 2)) / b.max((1, 2))
        moved = np.abs(a - b).sum((1, 2)) / b.sum((1, 2)) / 2
        print(
            f"e_track with {dt} s next to 60 s, for ten regions: largest difference "
            f"{np.median(worst):.1%} (median) to {worst.max():.1%} of the maximum; "
            f"{np.median(moved):.1%} to {moved.max():.1%} of the water in another place"
        )


if __name__ == "__main__":
    if sys.argv[1].startswith("do_"):
        time.sleep(0)
        globals()[sys.argv[1]](sys.argv[2])
    else:
        dict(timestep=timestep, bitwise=bitwise, crash=crash, bits=bits)[sys.argv[1]]()
