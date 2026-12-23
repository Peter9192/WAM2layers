"""Is the table of all Eiffel cells what the core says? One region at a time, both directions.

    python scripts/check_every_pixel.py <layers folder> <table folder> [coarsen]

Takes about 2 minutes and 2 GB. Also prints what the table says about the whole map.
"""

import sys
import time
from pathlib import Path

import numpy as np

import wam2layers as wam
from wam2layers.wings import every_pixel, fast

table = every_pixel.Table(sys.argv[2])


def facts():
    """How far does water travel between evaporating and raining out on this map?"""
    lat, lon = np.meshgrid(table.latitude, table.longitude, indexing="ij")
    y, x = np.deg2rad(lat.ravel()), np.deg2rad(lon.ravel())
    bins = np.array([0, 100, 250, 500, 1000, 2000, 4000, 20000])
    kg, metres, own = np.zeros(len(bins) - 1), 0.0, 0.0
    for a in range(0, table.cells, 256):
        rows, some = table.open("forward")[a : a + 256].astype(float), slice(a, a + 256)
        cos = np.sin(y[some, None]) * np.sin(y)
        cos += np.cos(y[some, None]) * np.cos(y) * np.cos(x[some, None] - x)
        km = 6371 * np.arccos(cos.clip(-1, 1))
        kg += np.histogram(km, bins, weights=rows)[0]
        metres += (km * rows).sum()
        own += rows[np.arange(len(rows)), np.arange(a, a + len(rows))].sum()
    total = kg.sum()
    print(
        f"{total / table.evaporation.sum():.1%} of the evaporation rains out on the map,"
    )
    print(
        f"which is {total / table.rain.sum():.1%} of the rain; on average {metres / total:.0f} km away"
    )
    print(f"{own / total:.2%} falls in the cell where it evaporated")
    for low, high, part in zip(bins, bins[1:], kg / total):
        print(f"  {low:5} to {high:5} km: {part:.1%}")


def check():
    forcing = wam.open_forcing(str(Path(sys.argv[1]) / "*.nc"))
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 1  # the same as for `make`
    if size > 1:
        forcing = (
            forcing.coarsen(latitude=size, longitude=size, boundary="trim")
            .mean()
            .load()
        )
    box = wam.region([5.5, 49.5, 7.5, 51], forcing)
    atlantic = wam.region([-50, 33, -40, 40], forcing)
    flow = wam.Flow(forcing, longest_step=600)
    for name, tag, question, ask in (
        ("rain on the Eifel", box, "rain", table.origin),
        ("evaporation from the Atlantic", atlantic, "evaporation", table.fate),
    ):
        start = time.time()
        found, kg = ask(tag.values)
        middle = time.time()
        core = flow.track(**{question: tag}, engine=fast)
        want = (core.found * core.area).values
        print(
            f"{name}: table {middle - start:.2f} s, tracking {time.time() - middle:.0f} s"
        )
        print(
            f"  largest difference {abs(found - want).max() / want.max():.1e} of the largest cell"
        )
        print(
            f"  total {found.sum() / want.sum() - 1:+.1e}, misplaced {wam.misplaced(found, want):.1e}"
        )
        print("  table:", {k: f"{v / kg[question]:.2%}" for k, v in kg.items()})
        of = wam.budget(core)
        print("  core: ", {k: f"{float(of[k] / of.tagged):.2%}" for k in of})


facts()
check()
