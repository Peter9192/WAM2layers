"""C. What does numerical diffusion do? The same runs, with other ways to calculate the wind.

uv run assumptions/c_diffusion.py blob           # a blob in a wind that turns, with a known answer
uv run assumptions/c_diffusion.py eifel          # or eifel-short or africa
uv run assumptions/c_diffusion.py africa 4       # with each cell divided in 4 x 4: an hour or more

- upwind: as in the package. All water in a cell is as likely to leave it
- mc: a second-order scheme with a limiter ("monotonized central", van Leer 1977). It looks at the
  neighbours to see on which side of the cell the tracked water is. Adapted from our branch `trailblaze`
- finer cells, with the same wind and water as in the original cell
"""

import sys

import numpy as np
import pandas as pd
from common import run


def find_flows(eastward, northward, n=1):
    """Return the water that moves between cells: to the next column (east) and row (south).

    If cells are divided in n x n: between the original cells, the flow is the same as without that.
    Within an original cell, it changes linearly from one side to the other.
    """
    if n > 1:
        rows, columns = (x // n for x in eastward.shape[1:])
        shape = eastward.shape[0], rows, n, columns, n
        eastward = eastward.reshape(shape).sum(axis=2).mean(axis=-1)
        northward = northward.reshape(shape).sum(axis=-1).mean(axis=2)
    # As in `tracking.advect`: the average of the cells on both sides. None at the edges
    east = np.zeros(eastward.shape)
    east[:, :, :-1] = (eastward[:, :, :-1] + eastward[:, :, 1:]) / 2
    south = np.zeros(northward.shape)
    south[:, :-1] = -(northward[:, :-1] + northward[:, 1:]) / 2
    if n > 1:
        west, north = np.roll(east, 1, axis=2), np.roll(south, 1, axis=1)
        west[:, :, 0], north[:, 0] = 0, 0
        part = (np.arange(n) + 1) / n
        fine = west[..., None] + (east - west)[..., None] * part
        east = np.repeat(fine.reshape(*west.shape[:2], -1), n, axis=1) / n
        fine = north[:, :, None] + (south - north)[:, :, None] * part[:, None]
        south = np.repeat(fine.reshape(west.shape[0], -1, west.shape[2]), n, axis=2) / n
    return east, south


def move(fraction, flow, water, axis, limited):
    """Return the change of the tracked water by the flow to the next cell along one axis [kg]."""
    following, before, after_next = (np.roll(fraction, k, axis) for k in [-1, 1, -2])
    forward = flow > 0
    upwind = np.where(forward, fraction, following)
    value = upwind
    if limited:
        # If the fraction keeps increasing in the direction of the wind, there is more tracked
        # water on that side of the cell, so more of it leaves. `ratio` compares the two slopes
        slope = np.where(forward, following, fraction) - upwind
        slope_before = upwind - np.where(forward, before, after_next)
        ratio = slope_before / np.where(slope == 0, 1, slope)
        part = np.maximum(0, np.minimum(np.minimum(2 * ratio, (1 + ratio) / 2), 2))
        courant = abs(flow) / np.where(forward, water, np.roll(water, -1, axis))
        value = upwind + part * np.maximum(1 - courant, 0) * slope / 2
    moves = flow * value
    return np.roll(moves, 1, axis) - moves


def advect_mc(fraction, eastward, northward, periodic=False, *, water, n=1):
    """Return how the tracked water changes by the wind: first east-west, then north-south."""
    east, south = find_flows(eastward, northward, n)
    change = move(fraction, east, water, 2, limited=True)
    new_water = water + np.roll(east, 1, axis=2) - east
    new_fraction = (fraction * water + change) / np.maximum(new_water, 1e-9)
    return change + move(new_fraction, south, new_water, 1, limited=True)


def advect_fine(fraction, eastward, northward, periodic=False, *, water, n=1):
    """Upwind, as in the package, for cells that are divided in n x n."""
    east, south = find_flows(eastward, northward, n)
    change = move(fraction, east, water, 2, limited=False)
    return change + move(fraction, south, water, 1, limited=False)


def in_cells_of(n, advect):
    """Return the same function, for cells that are divided in n x n."""

    def advect_in_finer_cells(*args, water):
        return advect(*args, water=water, n=n)

    advect_in_finer_cells.__name__ = f"{advect.__name__} in {n} x {n}"
    return advect_in_finer_cells


def turn_a_blob():
    """Move a blob in a wind that turns around once. Without diffusion it comes back as it was.

    The wind is 10 m/s everywhere, and the blob is as large as a region that we would tag
    """
    size, hours, blobs, maps = 120, 96, {}, {}
    dx, dt = 27.8e3, 600  # m, s
    for name, advect, n in [
        ("upwind", advect_fine, 1),
        ("mc", advect_mc, 1),
        ("upwind, 2 x 2", advect_fine, 2),
        ("upwind, 4 x 4", advect_fine, 4),
    ]:
        x = (np.arange(size * n) + 0.5) / n - size / 2
        start = np.exp(-(x**2 + x[:, None] ** 2) / (2 * 3**2))[None]
        tracked, water = start.copy(), np.ones(start.shape) / n**2
        tracked *= water
        steps = hours * 3600 // dt * n
        for step in range(steps):
            angle = 2 * np.pi * (step + 0.5) / steps
            u, v = (10 * f(angle) * dt / n / dx for f in [np.cos, np.sin])
            flows = np.full(start.shape, u / n), np.full(start.shape, v / n)
            tracked = tracked + advect(tracked / water, *flows, water=water, n=n)
        mass = tracked[0] / tracked.sum()
        variance = (mass * x**2).sum()
        wrong = 50 * abs(mass - start[0] / start.sum()).sum()
        maps["start"], maps[name] = (x, start[0]), (x, (tracked / water)[0])
        blobs[name] = {
            "highest": (tracked / water).max(),
            "extra spread (km)": np.sqrt(max(variance - 3**2, 0)) * dx / 1000,
            "elsewhere (%)": wrong,
            "lowest": (tracked / water).min(),
        }
    # Each step adds |u| dx dt (1 - C) in x, and the same for v in y. Here for x
    c = abs(10 * np.cos(np.linspace(0, 2 * np.pi, 10000))) * dt / dx
    theory = np.sqrt((c * (1 - c)).mean() * hours * 3600 / dt) * dx / 1000
    print(pd.DataFrame(blobs).T.round(3))
    print(f"Theory for the extra spread of upwind: {theory:.0f} km")
    return maps


if __name__ == "__main__":
    if sys.argv[1] == "blob":
        turn_a_blob()
    elif len(sys.argv) == 3:
        n = int(sys.argv[2])
        # Smaller cells need shorter steps: as much of the water in a cell may leave in each
        settings = {"refine": n, "timestep": 120 / n}
        run(
            sys.argv[1],
            "diffusion",
            {
                f"upwind, {n} x {n}": settings
                | {"advect": in_cells_of(n, advect_fine)},
                f"mc, {n} x {n}": settings | {"advect": in_cells_of(n, advect_mc)},
            },
        )
    else:
        run(sys.argv[1], "diffusion", {"upwind": {}, "mc": {"advect": advect_mc}})
