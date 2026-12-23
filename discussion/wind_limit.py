"""What does limit 1 instead of 1/2 on the horizontal flux do on the globe and near the poles?

    python tools/mirror.py arco data/arco 2021-07-14T00 2021-07-14T12       (4.7 GB)
    python discussion/wind_limit.py            all cases, both directions
    python discussion/wind_limit.py arco       one case: arco, globe1 or globe5

The number is written in kernel.py as `0.5 * start[i]`. Here a copy of that file with another
number is used; the model itself stays as it is. The vertical flux has the repaired units of rain
and evaporation, except in the runs that are called "old".

"Misplaced": half of the sum of the absolute differences between two maps in kg, after giving both the
same total. The reference is a much shorter step, with limit 1.
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
FOLDER = ROOT / "runs/wind-limit"
HOUR = 3600

ARCO_REGIONS = {
    "88-90 N": (-180, 88, 180, 90),
    "80-85 N": (0, 80, 60, 85),
    "Greenland 72-78 N": (-55, 72, -25, 78),
    "Laptev Sea 70-76 N": (100, 70, 150, 76),
    "Siberia 60-68 N": (70, 60, 110, 68),
    "Rhine 47-52 N": (4, 47, 12, 52),
    "N Atlantic 45-55 N": (-40, 45, -20, 55),
    "Amazon 10 S-5 N": (-70, -10, -55, 5),
    "S Ocean 50-60 S": (60, -60, 100, -50),
    "Antarctica 66-72 S": (60, -72, 110, -66),
    "80-88 S": (-180, -88, 180, -80),
}
MADE_UP_REGIONS = {
    "78-90 N": (-180, 78, 180, 90),
    "60-75 N": (0, 60, 60, 75),
    "40-55 N": (0, 40, 60, 55),
    "10 S-10 N": (-60, -10, 0, 10),
    "78-90 S": (-180, -90, 180, -78),
}
# case: regions, hours, reference step, runs (limit, step)
CASES = {
    "arco": (
        ARCO_REGIONS, 12, 20,
        [(1, 60), (0.5, 240), (1, 240), (0.5, 480), (0.75, 480), (1, 480),
         (0.5, 600), (1, 600)],
    ),
    "globe1": (
        MADE_UP_REGIONS, 240, 30,
        [(0.5, 240), (1, 240), (0.5, 480), (0.75, 480), (1, 480), (0.5, 1200), (1, 1200)],
    ),
    "globe5": (
        MADE_UP_REGIONS, 1440, 60,
        [(0.5, 240), (1, 240), (0.5, 480), (1, 480), (0.5, 1200), (1, 1200),
         (0.5, 3600), (1, 3600)],
    ),
}  # fmt: skip


def patched_kernel(limit):
    """kernel.py with another limit, as the kernel that everything else imports."""
    source = (ROOT / "src/wam2layers/scale/kernel.py").read_text()
    assert source.count("0.5 * start[i]") == 1
    path = FOLDER / f"kernels/kernel_{limit}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = source.replace("0.5 * start[i]", f"{float(limit)} * start[i]")
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    import wam2layers.scale as package

    spec = importlib.util.spec_from_file_location("wam2layers.scale.kernel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["wam2layers.scale.kernel"] = package.kernel = module
    spec.loader.exec_module(module)
    return module


def prepare(case):
    sys.path.append(str(ROOT / "tools"))
    from global_checks import LEVELS

    from wam2layers.scale import clock, example, sources
    from wam2layers.scale.prepare import prepare

    path = FOLDER / f"{case}.zarr"
    if case == "arco":
        first, last = (
            clock.seconds(f"2021-07-14T{h}:00", "proleptic_gregorian")
            for h in ("00", "12")
        )
        args = sources.CloudERA5, (str(ROOT / "data/arco"), LEVELS)
    else:
        grid = (181, 360, 1, 10) if case == "globe1" else (46, 72, 6, 60)
        times = example.Example(*grid).times
        first, last = int(times[0]), int(times[-1])
        args = example.Example, grid
    prepare(path, *args, first, last, 2, log=lambda *_: None)


def one_run(case, direction, limit, step, old, kvf=3):
    kernel = patched_kernel(limit)
    from wam2layers.scale import grid, track
    from wam2layers.scale.settings import mask
    from wam2layers.scale.store import Store

    assert track.kernel is kernel
    regions, hours, _, _ = CASES[case]
    store = Store(FOLDER / f"{case}.zarr")
    start = int(store.times[0])
    end = start + hours * HOUR
    tracers = [track.Tracer(n, mask(b, store), start, end) for n, b in regions.items()]
    if (
        old
    ):  # as main: rain and evaporation divided by the area. Only the flux, not the grid.
        original = kernel.winds
        kernel.winds = lambda *a: original(*a[:-1], True)
    run = track.Run(direction, start, end, step, hours * HOUR, tracers, kvf)
    folder = FOLDER / f"runs/{case}-{direction}-{limit}-{step}-{old}"
    shutil.rmtree(folder, ignore_errors=True)
    lines = []
    results = track.track(store, run, folder, lines.append, threads=4)
    area = grid.cell_sizes(store.lat, store.lon)[0][:, None]

    def total(name):
        return results.group[name][:].sum(0).astype("f8") * area

    if direction == "backward":
        source = total("e_track")
    else:
        source = total("p_track_upper") + total("p_track_lower")
    tagged = total(results.names[0]).sum((1, 2))
    np.savez(
        output(case, direction, limit, step, old), source=source, tagged=tagged,
        gains=total("gains").sum((1, 2)), losses=total("losses").sum((1, 2)),
        gains_by_row=total("gains").sum((0, 2)), lat=store.lat,
        limited=float(lines[-1].split("most ")[1].split("%")[0]),
    )  # fmt: skip
    shutil.rmtree(folder)
    return np.load(output(case, direction, limit, step, old))


def room(step=1200):
    """Is the water that limit 1 creates due to the vertical exchange, which comes on top?

    Prints gains / tagged in %, per region, on the coarse made-up globe, forward:
        python discussion/wind_limit.py room <limit> <kvf>
    """
    global FOLDER
    stores = FOLDER
    FOLDER = stores / "room"  # keep these apart from the other runs
    FOLDER.mkdir(exist_ok=True)
    if not (FOLDER / "globe5.zarr").exists():
        (FOLDER / "globe5.zarr").symlink_to(stores / "globe5.zarr")
    limit = float(sys.argv[2])
    kvf = float(sys.argv[3])
    run = one_run("globe5", "forward", limit, step, False, kvf)
    text = "".join(f"{100 * x:9.3f}" for x in run["gains"] / run["tagged"])
    print(f"limit {limit}, kvf {kvf}: {text}", flush=True)


def output(case, direction, limit, step, old=False):
    return FOLDER / f"{case}-{direction}-{limit}-{step}{'-old' if old else ''}.npz"


def report(case, direction, limit, step, reference, old=False):
    run = np.load(output(case, direction, limit, step, old))
    a, b = run["source"], reference["source"]
    found = a.sum((1, 2)) / b.sum((1, 2)) - 1
    parts = a / a.sum((1, 2))[:, None, None] - b / b.sum((1, 2))[:, None, None]
    misplaced = 0.5 * abs(parts).sum((1, 2))
    print(
        f"limit {limit}, {step} s{', old flux' if old else ''}: "
        f"at most {run['limited']:.1f}% of the cells limited"
    )
    for name, values in [
        ("misplaced", misplaced),
        ("found, difference", found),
        ("gains / tagged", run["gains"] / run["tagged"]),
        ("losses / tagged", run["losses"] / run["tagged"]),
    ]:
        print(f"  {name:18}" + "".join(f"{100 * x:9.3f}" for x in values), flush=True)


def faces(case, step=480):
    """How often does more water leave a cell through its faces than it holds?

    The limit is applied at the centre of a cell. The flux through a face is the mean of two
    cells, so a cell can lose more than its own limit allows, if its neighbour holds more water.
    """
    from wam2layers.scale import grid
    from wam2layers.scale.store import Store

    store = Store(FOLDER / f"{case}.zarr")
    area, dx, dy = grid.cell_sizes(store.lat, store.lon)
    around = [(store.read(5), store.read(6), 0.5)] * 3
    lat = abs(store.lat)
    print(
        f"\n#### {case}, {step} s: cells that lose more through their faces than they hold"
    )
    for limit in (0.5, 0.75, 1, 100):
        kernel = patched_kernel(limit)
        w = kernel.Work(store.ny, store.nx)
        kernel.winds(w, *around, area, dx, dy, step, 3, 1, True, False)
        out = np.maximum(w.fxe[..., 1:-1], 0) - np.minimum(w.fxe[..., :-2], 0)
        out += np.maximum(w.fyn[:, :-1, 1:-1], 0) - np.minimum(w.fyn[:, 1:, 1:-1], 0)
        part = out * step / (w.s0[..., 1:-1] * area[:, None])
        text = ""
        for low, high in ((80, 89.9), (60, 80), (30, 60), (0, 30)):
            rows = part[:, (lat >= low) & (lat < high)]
            text += (
                f"  {low}-{high:.0f}: {(rows > 1).mean():.3%}, most {rows.max():.2f};"
            )
        print(f"limit {limit}:{text}", flush=True)


def start(*args):
    if args[0] == "run" and output(*args[1:5], old=args[5]).exists():
        return
    command = [sys.executable, "-W", "ignore", __file__, *map(str, args)]
    subprocess.run(command, check=True)


def main(cases):
    for case in cases:
        regions, _, short, runs = CASES[case]
        start("prepare", case)
        start("faces", case)
        print(f"\n#### {case}, in %, for: " + "; ".join(regions))
        for direction in ("backward", "forward"):
            start("run", case, direction, 1, short, 0)
            reference = np.load(output(case, direction, 1, short))
            print(f"\n## {direction}, reference: limit 1, {short} s", flush=True)
            report(case, direction, 1, short, reference)
            for limit, step in runs:
                start("run", case, direction, limit, step, 0)
                report(case, direction, limit, step, reference)
            if (
                case == "arco" and direction == "backward"
            ):  # the same with the flux of main, also in the reference
                start("run", case, direction, 1, 60, 1)
                reference = np.load(output(case, direction, 1, 60, True))
                print("reference from here: old flux, limit 1, 60 s")
                for limit in (0.5, 1):
                    start("run", case, direction, limit, 480, 1)
                    report(case, direction, limit, 480, reference, True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare(sys.argv[2])
    elif sys.argv[1:2] == [
        "more"
    ]:  # one case, after the others: <case> <step> <limits>
        case, step, *limits = sys.argv[2:]
        for direction in ("forward", "backward"):
            reference = np.load(output(case, direction, 1, CASES[case][2]))
            print(f"\n## {case}, {direction}")
            for limit in map(float, limits):
                start("run", case, direction, limit, step, 0)
                report(case, direction, limit, step, reference)
    elif sys.argv[1:2] == ["room"]:
        room()
    elif sys.argv[1:2] == ["faces"]:
        faces(sys.argv[2], *map(int, sys.argv[3:]))
    elif sys.argv[1:2] == ["run"]:
        case, direction, limit, step, old = sys.argv[2:]
        limit = float(limit) if "." in limit else int(limit)
        one_run(case, direction, limit, int(step), old == "1")
    else:
        main(sys.argv[1:] or list(CASES))
