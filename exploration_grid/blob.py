"""A blob in a wind that turns around an axis: conservation, distance, speed, on several grids."""

import time

import numpy as np
from grid import *

rng = np.random.default_rng(0)


def run(name, grid, axis, start, angle, scheme=advect_layers, courant=0.4):
    axis = np.array(axis, float) / np.linalg.norm(axis)
    x = grid.centre
    r = np.hypot(x[:, 0], x[:, 1])
    east = np.stack([-x[:, 1] / r, x[:, 0] / r, 0 * r], 1)
    north = np.cross(x, east)
    wind = np.cross(axis, x) * 40.0  # 40 m/s at the equator of the rotation
    fx, fy = (30 * np.einsum("ij,ij->i", wind, v)[None] for v in (east, north))
    flow = grid.flow(fx, fy)
    water0 = 30 * grid.area[None]
    leaves = (abs(flow) @ abs(grid.receive).T) / 2
    total = angle * RADIUS / 40.0
    n = int(np.ceil(total * (leaves / water0).max() / courant))
    dt = total / n
    blob = np.exp(-((np.arccos(np.clip(x @ start, -1, 1)) / np.radians(6)) ** 2))[None]
    water, tracked = water0.copy(), blob * water0
    before = tracked.sum()
    t = time.time()
    for _ in range(n):
        fraction = tracked / water
        tracked = tracked + dt * scheme(fraction, flow, grid)
        water = water + dt * grid.add_up(flow)
        # As in WAM2layers: what reaches the edge of a region leaves, and there the input gives the water
        tracked[:, grid.edge], water[:, grid.edge] = 0, water0[:, grid.edge]
    t = time.time() - t
    c0 = (blob * water0 @ x)[0]
    c1 = (tracked @ x)[0]
    flat = lambda v: v - (v @ axis) * axis
    a, b = flat(c0), flat(c1)
    moved = np.arctan2(np.cross(a, b) @ axis, a @ b)
    print(
        f"{name:28s} cells {len(grid.area):6d} steps {n:5d} moved {moved / angle:.4f} of expected, "
        f"kept {tracked.sum() / before - 1:+.1e}, lowest {(tracked / water).min():+.1e}, "
        f"peak {(tracked / water).max():.2f}, water drifts {abs(water / water0 - 1).max():.1e}, {t:.1f} s"
    )


if __name__ == "__main__":
    for name, s in [("upwind", advect_layers), ("mc", advect_mc)]:
        c = 0.4
        L = lambert()
        print(
            "Lambert area against plane:",
            (L.area / 22e3**2).min(),
            (L.area / 22e3**2).max(),
            "edge cells",
            L.edge.sum(),
        )
        start = to_xyz(-2.0, 50.0)
        run("Lambert 22 km, " + name, L, [0, 0, 1], start, np.radians(18), s, c)
        run(
            "Lambert 22 km, turned, " + name,
            L,
            to_xyz(8.0, 50.0),
            to_xyz(-2.0, 50.0),
            np.radians(60),
            s,
            c,
        )
        G = latlon(1.5)
        run(
            "lat-lon 1.5, equator, " + name,
            G,
            [0, 0, 1],
            to_xyz(0, 20),
            np.radians(60),
            s,
            c,
        )
        run(
            "lat-lon 1.5, over pole, " + name,
            latlon(3.0),
            [0, 1, 0],
            to_xyz(0, 30),
            np.radians(-120 + 240),
            s,
            c,
        )
        try:
            H = healpix(32)
        except ImportError:
            continue
        print(
            "HEALPix area spread",
            H.area.min() / H.area.mean(),
            H.area.max() / H.area.mean(),
            "sum",
            H.area.sum() / (4 * np.pi * RADIUS**2),
            "faces",
            len(H.first),
            "edges",
            H.edge.sum(),
        )
        run(
            "HEALPix 32, equator, " + name,
            H,
            [0, 0, 1],
            to_xyz(0, 20),
            np.radians(60),
            s,
            c,
        )
        run(
            "HEALPix 32, over pole, " + name,
            H,
            [0, 1, 0],
            to_xyz(0, 30),
            np.radians(120),
            s,
            c,
        )
