"""One global hour from 20 pressure levels to two layers: `main`, plain numpy, and numba.

Made-up air. The functions are main's, ours, and that of scale. Run with the Python of scale:

    ../scale/.venv/bin/python discussion/two_layers_speed.py <main|numpy|numba> [threads]
"""

import os
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

version = sys.argv[1]
os.environ["NUMBA_NUM_THREADS"] = sys.argv[2] if len(sys.argv) > 2 else "1"

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "forcing"))

lat, lon = np.arange(90, -90.1, -0.25), np.arange(-180, 180, 0.25)
level = np.linspace(5000, 100000, 20)
random = np.random.default_rng(0)
shape = (lat.size, lon.size)


def field(low, high, *extra):
    return random.uniform(low, high, (*extra, *shape)).astype("f4")


names = ("latitude", "longitude")
air = xr.Dataset(
    {
        n: (("level", *names), field(*r, 20))
        for n, r in {"q": (0.001, 0.01), "u": (-20, 20), "v": (-20, 20)}.items()
    },
    {"level": level, "latitude": lat, "longitude": lon},
)
ground = xr.Dataset(
    {
        n: (names, field(*r))
        for n, r in {"p": (60000, 102000), "q": (0.001, 0.01), "u": (-9, 9), "v": (-9, 9)}.items()
    },
    {"latitude": lat, "longitude": lon},
)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run():
    if version == "numpy":
        from era5_pressure_levels import two_layers

        return two_layers(air.assign(p=air.level), ground).s_lower.values
    if version == "numba":
        from wam2layers.scale.kernel import LOWER, S
        from wam2layers.scale.layers import two_layers

        raw = {n: air[n].values for n in "quv"} | {"p": level, "ps": ground.p.values}
        raw |= {n + "s": ground[n].values for n in "quv"}
        raw |= {"precip": ground.p.values, "evap": ground.p.values}
        return two_layers(raw, (0.72878581, 7438.803223))[S + LOWER]

    from wam2layers.preprocessing import shared

    surface = ground.rename(p="ps", q="qs", u="us", v="vs")
    config = SimpleNamespace(
        pressure_boundary_factor=0.72878581, pressure_boundary_offset=7438.803223
    )
    data, boundary = shared.extend_pressurelevels(air, surface, config)
    data, dp = shared.interp_dp_midpoints(data)
    data = shared.mask_below_surface_data(data, surface["ps"])
    water = data["q"] * dp / 9.80665
    lower = data["p"] >= boundary.broadcast_like(data["p"])
    parts = [water, data["u"] * water, data["v"] * water]
    result = [p.where(layer).sum("level") for p in parts for layer in (lower, ~lower)]
    return result[0].transpose(*names).values


run()  # compiles, or warms up
start = time.perf_counter()
result = run()
seconds = time.perf_counter() - start
extra = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
print(
    f"{version} {sys.argv[2:]}: {seconds:.2f} s, "
    f"{extra:.0f} MB extra, mean {result.mean():.4f} kg/m2"
)
