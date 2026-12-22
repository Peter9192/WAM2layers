"""Compare the numpy solver with a version in numba, on realistic input.

uv run --with numba python trailblaze/numba_step.py <config file>
"""

import sys
import time

import numba
import numpy as np

from wam2layers import model as core
from wam2layers.config import Config
from wam2layers.track import simulation

captured = {}


def capture(*args):
    captured["args"] = args
    return core.step(*args)


@numba.njit(parallel=True)
def numba_step(
    s_track, s_start, s_end, fx, fy, fz, source, sink, area, dt, kvf, periodic
):
    _, n_lat, n_lon = s_track.shape
    fraction = np.empty_like(s_start)
    new, tracked = np.empty_like(s_start), np.empty_like(s_start)
    losses, gains = np.zeros((n_lat, n_lon)), np.zeros((n_lat, n_lon))

    for j in numba.prange(n_lat):
        for k in range(2):
            for i in range(n_lon):
                fraction[k, j, i] = min(s_track[k, j, i] / s_start[k, j, i], 1.0)

    for j in numba.prange(n_lat):
        for i in range(n_lon):
            boundary = j in (0, n_lat - 1) or (not periodic and i in (0, n_lon - 1))
            low, up = fraction[0, j, i], fraction[1, j, i]
            f = fz[j, i]
            down = f * (up if f >= 0 else low) + kvf * abs(f) * (up - low)
            s = [0.0, 0.0]
            for k in range(2):
                transport = 0.0
                if not boundary:
                    c, u, v = fraction[k], fx[k, j - 1], fy[k]
                    # without periodic boundaries, there are no outer interfaces
                    iw = i if periodic else i - 1
                    west, east = u[iw], u[iw + 1]
                    north, south = v[j - 1, iw], v[j, iw]
                    here = c[j, i]
                    transport = (
                        west * (c[j, i - 1] if west > 0 else here)
                        - east * (here if east > 0 else c[j, (i + 1) % n_lon])
                        + south * (c[j + 1, i] if south > 0 else here)
                        - north * (here if north > 0 else c[j - 1, i])
                    ) / area[j, 0]
                exchange = down if k == 0 else -down
                out = dt * sink[k, j, i] * fraction[k, j, i]
                tracked[k, j, i] = out
                s[k] = (
                    s_track[k, j, i]
                    + dt * (transport + exchange + source[k, j, i])
                    - out
                )
            if boundary:
                losses[j, i] = s[0] + s[1]
                new[0, j, i] = new[1, j, i] = 0
                continue
            excess = (max(s[0] - s_end[0, j, i], 0), max(s[1] - s_end[1, j, i], 0))
            for k in range(2):
                value = s[k] - excess[k] + excess[1 - k]
                gains[j, i] += max(-value, 0)
                value = max(value, 0)
                losses[j, i] += max(value - s_end[k, j, i], 0)
                new[k, j, i] = min(value, s_end[k, j, i])
    return new, tracked, losses, gains


simulation.step = capture
sim = simulation.Simulation(Config.from_yaml(sys.argv[1]))
for _ in range(3):
    sim.step()
args = [np.asarray(a, "float64") if np.ndim(a) else a for a in captured["args"]]


def seconds(function, n=10):
    start = time.perf_counter()
    for _ in range(n):
        result = function(*args)
    return (time.perf_counter() - start) / n, result


start = time.perf_counter()
numba_step(*args)
print(f"compilation {time.perf_counter() - start:.1f} s")
time_numpy, expected = seconds(core.step)
print(f"numpy {time_numpy:.4f} s")
for threads in (1, 4, 8):
    numba.set_num_threads(threads)
    time_numba, result = seconds(numba_step)
    print(
        f"numba, {threads} threads: {time_numba:.4f} s, {time_numpy / time_numba:.0f}x"
    )
print(
    "largest difference [kg/m2] in s_track, tracked, losses, gains:",
    [float(abs(a - b)[..., 1:-1, :].max()) for a, b in zip(result, expected)],
)
