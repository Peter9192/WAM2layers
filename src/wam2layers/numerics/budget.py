"""Run many variants of one case, one change at a time, and keep the results on disk."""

import time
from multiprocessing import get_context
from pathlib import Path

import numba
import numpy as np

from wam2layers.numerics.case import Case, coarser_input
from wam2layers.numerics.main_scheme import track_main
from wam2layers.numerics.parcels import track_parcels
from wam2layers.numerics.scheme import track

KEEP = ["track", "tagged", "edge", "residual", "gains", "clipped", "m", "batches", "limited", "substeps"]
SHORT = 60.0  # [s] a time step for which the scheme of main needs no wind limit

# Everything in the budget is relative to one of these two
MAIN = dict(model=track_main)
BEST = dict(model=track, timestep=1200.0)


def experiments(dt):
    """Name -> settings. dt: time step of the config."""
    main = lambda **k: MAIN | k
    best = lambda **k: BEST | k
    correct = dict(bug_area=False, rain_by_interval=True, main_geometry=False)
    free = dict(timestep=SHORT, wind_limit=False, limit_fz=False, clip=False)
    return {
        "main": main(),
        # One change from main
        "main: balance corrected": main(bug_area=False),
        "main: rain at its own time": main(rain_by_interval=True),
        "main: exact geometry": main(main_geometry=False),
        "main: no limit on Fv": main(limit_fz=False),
        "main: no clipping": main(clip=False),
        "main: short step, limits as before": main(timestep=SHORT, wind_limit=dt),
        "main: short step, no wind limit": main(timestep=SHORT, wind_limit=False),
        "main: step 240 s": main(timestep=240.0),
        "main: step 600 s": main(timestep=600.0),
        "main: step 1200 s": main(timestep=1200.0),
        # All changes, one after the other
        "path 1: balance": main(bug_area=False),
        "path 2: + rain and geometry": main(**correct),
        "path 3: + short step": main(**correct, timestep=SHORT, wind_limit=dt),
        "path 4: + no limits": main(**correct, **free),
        "path 5: other code, donor cell": best(order=1, timestep=dt),
        # The better scheme: is it converged?
        "best": best(),
        "best: dt 480": best(timestep=480.0),
        "best: dt 3600": best(timestep=3600.0),
        "best: donor cell": best(order=1),
        "best: rain interpolated": best(rain_by_interval=False),
        # What the equations leave open
        "best: residual untagged": best(residual="untagged"),
        "best: residual unknown": best(residual="unknown"),
        "best: kvf 0": best(kvf=0.0),
        "best: kvf 1": best(kvf=1.0),
        "best: kvf 10": best(kvf=10.0),
        "best: kvf 100": best(kvf=100.0),
        "best: rain from upper": best(rain_layers="upper"),
        "best: rain from lower": best(rain_layers="lower"),
        "best: input 3h": best(hours=3),
        "best: input 6h": best(hours=6),
        "best: input 0.5 deg": best(cells=2),
        "best: input 1 deg": best(cells=4),
        # Parcels
        "parcels": dict(model=track_parcels, number=2_000_000),
        "parcels: residual untagged": dict(
            model=track_parcels, number=2_000_000, residual="untagged"
        ),
    }


def refinements():
    """Finer grids for the same flow: slow."""
    return {
        f"best: refine {n}{', donor cell' if order == 1 else ''}": BEST | dict(refine=n, order=order)
        for n in (2, 4)
        for order in (3, 1)
    }


def layer_experiments(n):
    """More layers. With `kvf` 0 only the net vertical flux of the water balance moves water up or
    down; the others add mixing: everywhere like main, or in 3 hours below the boundary of main
    (about 850 hPa), and in 24 hours above it."""
    runs = {f"layers {n}: kvf 0": BEST | dict(kvf=0.0)}
    if n > 1:
        runs[f"layers {n}: kvf 3"] = dict(BEST)
    if n == 8:
        low, high = 1 / (3 * 3600), 1 / (24 * 3600)
        runs["layers 8: kvf 0, lowest 4 mixed in 3h"] = BEST | dict(kvf=0.0, mixing=[0] * 4 + [low] * 3)
        runs["layers 8: kvf 0, all mixed in 24h"] = BEST | dict(kvf=0.0, mixing=[high] * 4 + [low] * 3)
    return runs


def run(case: Case, settings):
    settings = dict(settings)
    model = settings.pop("model")
    hours, cells = settings.pop("hours", 1), settings.pop("cells", 1)
    if hours > 1 or cells > 1:
        case = coarser_input(case, hours, cells)
    start = time.time()
    result = model(case, **settings)
    result = {k: result[k] for k in KEEP if k in result}
    return result | {"seconds": time.time() - start, "lat": case.lat, "lon": case.lon}


def _path(folder, name):
    safe = "".join(c if c.isalnum() else "_" for c in name)
    return Path(folder) / f"{safe}.npz"


def _run_and_save(args):
    name, settings, folder = args
    numba.set_num_threads(1)
    result = run(_CASE, settings)
    np.savez_compressed(_path(folder, name), **result)
    return name, result["seconds"]


def run_all(case: Case, folder, runs, processes=4):
    """Run what isn't there yet, `processes` at a time (about 0.7 GB each for Eiffel)."""
    global _CASE
    _CASE = case  # shared with the processes, without a copy
    Path(folder).mkdir(parents=True, exist_ok=True)
    todo = [(n, s, folder) for n, s in runs.items() if not _path(folder, n).exists()]
    with get_context("fork").Pool(processes, maxtasksperchild=1) as pool:
        for name, seconds in pool.imap_unordered(_run_and_save, todo, chunksize=1):
            print(f"  {name}: {seconds:.0f} s", flush=True)
    return {name: load(folder, name) for name in runs}


def load(folder, name):
    with np.load(_path(folder, name)) as f:
        return {key: f[key] for key in f.files}
