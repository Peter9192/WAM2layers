"""Every pixel its own tracer: how much water evaporates in cell j and rains out in cell i?

Makes that table twice: forward (tag the evaporation of every cell) and backward (tag the
rain of every cell), over the whole period, with the scheme of WAM2layers 3.3 (upwind, two
layers), and the units of rain and evaporation repaired. If the model were consistent, the
two tables would be the same.

    python pairs.py <preprocessed folder> <output folder> [--coarsen 4] [--limit 0.5]
        [--dt 480] [--direction forward] [--block 2048] [--days 14] [--most 3]

The weather doesn't depend on the tracers, so each step is worked out once, as a few weights
per cell, and then applied to all tracers. Clipping isn't linear and is left out: `check`
(the smallest weight of a cell for itself) shows if it would have been needed.
"""

import argparse
import time
from pathlib import Path

import numba
import numpy as np
import xarray as xr

UPPER, LOWER = 0, 1
KVF = 3
TINY, ZERO = np.float32(1e-6), np.float32(0)  # kg
GROUP, PASS = 64, 6  # tracers next to each other in memory, and steps in one pass


def load(folder, coarsen, days):
    files = sorted(Path(folder).glob("*_fluxes_storages.nc"))
    ds = xr.concat(
        [xr.open_dataset(f).drop_vars(["latitude_bnds", "longitude_bnds"], errors="ignore") for f in files],
        "time", data_vars="minimal", join="outer",
    )
    ds = ds.isel(time=slice(0, 24 * days + 1)).astype("float64")
    if coarsen > 1:  # averages; the grid cells of 4 x 4 differ little in area
        ds = ds.coarsen(latitude=coarsen, longitude=coarsen, boundary="trim").mean()
    layered = {n: np.stack([ds[f"{n}_upper"], ds[f"{n}_lower"]], 1) for n in ("s", "fx", "fy")}
    lat, lon = ds.latitude.values, ds.longitude.values
    return lat, lon, layered | {"precip": ds.precip.values, "evap": ds.evap.values}


def grid(lat, lon):
    metres, radius = 111089.56, 6.371e6
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    north, south = np.deg2rad(lat + dlat / 2), np.deg2rad(lat - dlat / 2)
    area = np.deg2rad(dlon) * radius**2 * (np.sin(north) - np.sin(south))
    dx = dlon * metres * (np.cos(north) + np.cos(south)) / 2
    return area[:, None], dx[:, None], dlat * metres


def at(x, moment):
    k = min(int(moment), len(x) - 1)
    w = moment - k
    return x[k] if w == 0 else x[k] * (1 - w) + x[k + 1] * w


def ratio(a, b):
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(a.shape, b.shape)), where=b != 0)


def weights(data, area, dx, dy, k, per_hour, dt, limit, backward):
    """The part of the tracer in each neighbour that this cell gets in step k (in kg per kg).

    Returns weights [6, layer, lat, lon] for: itself, west, east, north, south, other layer;
    the part of the tracer that leaves by rain (or evaporation) [layer, lat, lon]; and the new
    water per layer, in kg.
    """
    s0, s1 = at(data["s"], k / per_hour), at(data["s"], (k + 1) / per_hour)
    fx, fy, precip, evap = (at(data[n], (k + 0.5) / per_hour) for n in ("fx", "fy", "precip", "evap"))
    s = s1 if backward else s0
    fx, fy, precip, evap = fx * dy * dt, fy * dx * dt, precip * dt, evap * dt
    total = abs(fx) + abs(fy)  # the wind limit of WAM2layers 3.3; there, limit = 1/2
    fx = np.sign(fx) * np.minimum(abs(fx), ratio(abs(fx), total) * limit * s * area)
    fy = np.sign(fy) * np.minimum(abs(fy), ratio(abs(fy), total) * limit * s * area)
    # Through the east and the south side of each cell; closed at the edge of the domain
    east, south = np.zeros_like(fx), np.zeros_like(fy)
    east[..., :-1] = (fx[..., :-1] + fx[..., 1:]) / 2
    south[..., :-1, :] = (fy[..., :-1, :] + fy[..., 1:, :]) / 2
    west, north = np.roll(east, 1, -1), np.roll(south, 1, -2)

    s_mean = (s0 + s1) / 2
    evaporation = np.stack([0 * evap, evap])
    inflow = (west - east + south - north) / area
    missing = s1 - s0 - inflow - evaporation + precip * s_mean / s_mean.sum(0)
    fz = missing[LOWER] - s1[LOWER] / s1.sum(0) * missing.sum(0)
    fz = np.clip(fz, -s_mean.min(0) / (KVF + 1), s_mean.min(0) / (KVF + 1))
    rain = precip * s / s.sum(0)
    sink, source = rain, evaporation
    if backward:  # everything flows back, and rain and evaporation trade places
        east, west, north, south, fz = -east, -west, -north, -south, -fz
        sink, source = source, sink

    mass, pos = s * area, lambda f: np.maximum(f, 0)
    down, up = pos(fz) + KVF * abs(fz), pos(-fz) + KVF * abs(fz)
    exchange = np.stack([down, up])  # what each layer gives to the other
    out = pos(east) + pos(-west) + pos(north) + pos(-south) + (exchange + sink) * area
    w = np.stack([
        1 - out / mass,
        pos(west) / np.roll(mass, 1, -1), pos(-east) / np.roll(mass, -1, -1),
        pos(-north) / np.roll(mass, 1, -2), pos(south) / np.roll(mass, -1, -2),
        (exchange * area / mass)[::-1],
    ])
    # Water that reaches the edge has left the domain
    w[..., [0, -1], :] = 0
    w[..., [0, -1]] = 0
    source = source * area
    source[..., [0, -1], :] = 0
    source[..., [0, -1]] = 0
    return w.astype("f4"), (sink / s).astype("f4"), source.astype("f4")


@numba.njit(parallel=True, fastmath={"contract"}, cache=True)
def steps(old, new, table, w, sink, source, owner):
    """Several steps for all tracers; the result ends up in old if their number is even.

    old and new are [group, lat, layer, lon, tracer], in kg; each group of tracers is done by
    one thread. Memory is the bottleneck, so a group takes all steps in one pass: row y of
    step n is done right after row y + 1 of step n - 1, while those rows are still in the cache.

    owner says for each cell which tracer (counted over all groups) gets its new water. Less
    than a milligram becomes 0: calculating with extremely small numbers is slow.
    """
    groups, ny, nz, nx, nt = old.shape
    for g in numba.prange(groups):
        for front in range(1, ny - 1 + len(w)):
            for n in range(len(w)):
                y = front - n
                if y < 1 or y > ny - 2:
                    continue
                before, after = (old[g], new[g]) if n % 2 == 0 else (new[g], old[g])
                for z in range(nz):
                    for x in range(1, nx - 1):
                        a, b, c = w[n, 0, z, y, x], w[n, 1, z, y, x], w[n, 2, z, y, x]
                        d, e, f = w[n, 3, z, y, x], w[n, 4, z, y, x], w[n, 5, z, y, x]
                        here, west, east = before[y, z, x], before[y, z, x - 1], before[y, z, x + 1]
                        north, south = before[y - 1, z, x], before[y + 1, z, x]
                        other, target = before[y, 1 - z, x], after[y, z, x]
                        for t in range(nt):
                            m = (a * here[t] + b * west[t] + c * east[t]
                                 + d * north[t] + e * south[t] + f * other[t])
                            target[t] = m if abs(m) > TINY else ZERO
                        gone, out = sink[n, z, y, x], table[g, y, x]
                        if gone > 0:
                            for t in range(nt):
                                out[t] += gone * here[t]
                        t = owner[y, x] - g * nt
                        if 0 <= t < nt:
                            target[t] += source[n, z, y, x]


def run(lat, lon, data, dt, limit, direction, block, output, most):
    """Write the table [where it was tagged, where it left the air], in kg.

    Every block of tracers is written when it is done, and a next call goes on from there.
    Stops after `most` blocks, so that other heavy work can have a turn.
    """
    area, dx, dy = grid(lat, lon)
    ny, nx, cells = lat.size, lon.size, lat.size * lon.size
    per_hour, backward = 3600 / dt, direction == "backward"
    n = int((len(data["s"]) - 1) * per_hour)
    order = range(n - 1, -1, -1) if backward else range(n)
    row = 4 * cells  # bytes
    done = output.stat().st_size // row if output.exists() else 0
    if done >= cells:
        return
    tagged, smallest, start = np.zeros(cells), 1.0, time.time()
    passes = [order[i : i + PASS] for i in range(0, n, PASS)]
    groups = block // GROUP
    for first in range(done, min(cells, done + most * block), block):
        owner = np.arange(cells).reshape(ny, nx) - first
        shape = (groups, ny, 2, nx, GROUP)
        old, new, part = np.zeros(shape, "f4"), np.zeros(shape, "f4"), np.zeros((groups, ny, nx, GROUP), "f4")
        for ks in passes:
            w, sink, source = (np.stack(x) for x in zip(*(
                weights(data, area, dx, dy, k, per_hour, dt, limit, backward) for k in ks)))
            steps(old, new, part, w, sink, source, owner)
            if len(ks) % 2:
                old, new = new, old
            if first == done:
                tagged += source.sum((0, 1)).ravel()
                smallest = min(smallest, w[:, 0, :, 1:-1, 1:-1].min())
        nt = min(block, cells - first)
        rows = part.transpose(0, 3, 1, 2).reshape(block, cells)[:nt]
        with open(output, "ab") as f:
            f.write(rows.tobytes())
        print(f"{first + nt}/{cells} cells, {time.time() - start:.0f} s", flush=True)
    np.save(output.with_name(output.stem + "_tagged.npy"), tagged)
    print(f"{output.name}: smallest weight of a cell for itself {smallest:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("output", type=Path)
    parser.add_argument("--coarsen", type=int, default=1)
    parser.add_argument("--limit", type=float, default=0.5)
    parser.add_argument("--dt", type=int, default=480)
    parser.add_argument("--direction", nargs="+", default=["forward", "backward"])
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--most", type=int, default=1000, help="blocks in this call")
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lat, lon, data = load(args.folder, args.coarsen, args.days)
    np.savez(args.output / "grid.npz", lat=lat, lon=lon, area=grid(lat, lon)[0])
    for direction in args.direction:
        name = f"{direction}_c{args.coarsen}_l{args.limit}_dt{args.dt}"
        output = args.output / f"{name}.f4"
        run(lat, lon, data, args.dt, args.limit, direction, args.block, output, args.most)
