"""Simple or clever? The same step with numpy, numpy in bands of rows, Dask, and numba.

python tools/engines.py        (needs runs/arco/two_layers.zarr, and dask)
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np

from wam2layers.scale import grid, kernel
from wam2layers.scale.store import Store

DT, KVF, SIGN = 480.0, 3.0, -1


def pad(a):
    return np.concatenate([a[..., -1:], a, a[..., :1]], axis=-1)


def numpy_step(before, after, water, tag, area, dx, dy, north_edge, south_edge):
    """One backward step for a band of rows, that has one extra row on each side
    (except at the poles). Returns the new water for the inner rows."""
    a, width = area[:, None], dx[:, None]
    at = lambda w, i: pad(
        before[i : i + 2] + w * (after[i : i + 2] - before[i : i + 2])
    )  # noqa: E731
    s0, s1 = at(0.1, 4), at(0.2, 4)
    fx, fy = at(0.15, 0) * dy, at(0.15, 2) * width
    rain, evap = pad(before[6] + 0.15 * (after[6] - before[6])), pad(
        before[7] + 0.15 * (after[7] - before[7])
    )
    total = (np.abs(fx) + np.abs(fy)) * DT
    room = 0.5 * s1 * a
    factor = np.where(total > room, room / np.where(total > 0, total, 1), 1)
    fx, fy = fx * factor, fy * factor

    mean = (s0 + s1) / 2
    both = mean.sum(0)
    ddx = np.zeros_like(fx)
    ddx[..., 1:-1] = (fx[..., 2:] - fx[..., :-2]) / 2
    ddy = np.gradient(fy, axis=1)
    sources = rain * mean / both
    sources[1] -= evap
    rest = s1 - s0 + DT * ((ddx - ddy) / a + sources)
    z = rest[1] - s1[1] / s1.sum(0) * rest.sum(0)
    limit = mean.min(0) / (KVF + 1)
    f = SIGN * np.clip(z, -limit, limit) / DT

    ratio = pad(np.minimum(water / s1[..., 1:-1], 1))
    u = SIGN * 0.5 * (fx[..., :-1] + fx[..., 1:])
    v = SIGN * 0.5 * (fy[:, :-1] + fy[:, 1:])
    flow_x = np.where(u > 0, u * ratio[..., :-1], u * ratio[..., 1:])
    flow_y = np.where(v > 0, v * ratio[:, 1:], v * ratio[:, :-1])
    down = np.where(f >= 0, f * ratio[0], f * ratio[1]) + KVF * np.abs(f) * (
        ratio[0] - ratio[1]
    )
    new = water.copy()
    gain = tag * (rain * s1 / s1.sum(0))[..., 1:-1]
    gain[1] -= (evap * ratio[1])[..., 1:-1]
    gain[0] -= down[..., 1:-1]
    gain[1] += down[..., 1:-1]
    new[:, 1:-1] += DT * (
        (
            flow_x[:, 1:-1, :-1]
            - flow_x[:, 1:-1, 1:]
            + (flow_y[:, 1:] - flow_y[:, :-1])[..., 1:-1]
        )
        / a[1:-1]
        + gain[:, 1:-1]
    )
    if north_edge:
        new[:, 0] = 0
    if south_edge:
        new[:, -1] = 0
    end = s0[..., 1:-1]
    over = np.maximum(0, new - end)
    new = np.clip(new - over + over[::-1], 0, end)
    return new[:, 0 if north_edge else 1 : None if south_edge else -1]


def bands(ny, n):
    edges = np.linspace(0, ny, n + 1).astype(int)
    return [
        (max(a - 1, 0), min(b + 1, ny), a == 0, b == ny)
        for a, b in zip(edges, edges[1:])
    ]


def main():
    store = Store("runs/arco/two_layers.zarr")
    before, after = store.read(5), store.read(6)
    area, dx, dy = grid.cell_sizes(store.lat, store.lon)
    ny, nx = store.ny, store.nx
    tag = np.zeros((ny, nx), "f4")
    tag[150:200, 700:760] = 1
    steps = 12

    def report(name, step):
        water = np.zeros((2, ny, nx))
        times = []
        for _ in range(steps):
            t = time.perf_counter()
            water = step(water)
            times.append(time.perf_counter() - t)
        print(f"{name:32}{np.median(times) * 1e3:8.0f} ms per step", flush=True)
        return water

    def slab(water, band):
        a, b, north, south = band
        r = slice(a, b)
        return numpy_step(
            before[:, r],
            after[:, r],
            water[:, r],
            tag[r],
            area[r],
            dx[r],
            dy,
            north,
            south,
        )

    whole = report("numpy", lambda w: slab(w, (0, ny, True, True)))
    for n in (16, 64):
        out = report(
            f"numpy, {n} bands",
            lambda w: np.concatenate([slab(w, b) for b in bands(ny, n)], 1),
        )
        assert np.array_equal(out, whole)
        for threads in (4, 8):
            with ThreadPoolExecutor(threads) as pool:
                out = report(
                    f"numpy, {n} bands, {threads} threads",
                    lambda w: np.concatenate(
                        list(pool.map(lambda b: slab(w, b), bands(ny, n))), 1
                    ),
                )
            assert np.array_equal(out, whole)

    import dask
    import dask.array as da

    for n, threads in ((16, 4), (16, 8), (64, 8)):
        with dask.config.set(scheduler="threads", num_workers=threads):
            edges = np.diff(np.linspace(0, ny, n + 1).astype(int))
            chunk = lambda a: da.from_array(
                a, chunks=(*a.shape[:-2], tuple(edges), nx)
            )  # noqa: E731
            fields = [chunk(before), chunk(after)]
            rows = [
                da.from_array(
                    np.broadcast_to(x[:, None], (ny, nx)).copy(),
                    chunks=(tuple(edges), nx),
                )
                for x in (area, dx)
            ]
            tags = chunk(tag)

            def block(b, a, w, t, ar, wi, block_info=None):
                j = block_info[0]["chunk-location"][-2]
                north, south = j == 0, j == n - 1
                r = slice(1 if north else 0, -1 if south else None)
                out = numpy_step(
                    b[:, r],
                    a[:, r],
                    w[:, r],
                    t[0, r],
                    ar[0, r, 0],
                    wi[0, r, 0],
                    dy,
                    north,
                    south,
                )
                return out

            def step(w):
                w = da.from_array(w, chunks=(2, tuple(edges), nx))
                stack = [x[None] for x in (tags, *rows)]
                deep = {0: 0, 1: 1, 2: 0}
                args = [
                    da.overlap.overlap(x, deep, {0: "none", 1: 0, 2: "none"})
                    for x in (*fields, w, *stack)
                ]
                return da.map_blocks(
                    block, *args, dtype="f8", chunks=((2,), tuple(edges), (nx,))
                ).compute()

            out = report(f"dask, {n} bands, {threads} threads", step)
            assert np.array_equal(out, whole)

    work = kernel.Work(ny, nx)
    for threads in (1, 4, 8):
        numba.set_num_threads(threads)
        totals = np.zeros((5, ny, nx))

        def step(w):
            around = [(before, after, x) for x in (0.1, 0.15, 0.2)]
            kernel.winds(work, *around, area, dx, dy, DT, KVF, SIGN, True, False)
            kernel.move(work, w, totals, tag, area, DT, KVF, SIGN, True)
            return w

        out = report(f"numba, {threads} threads", step)
        print(
            f"    difference with numpy: {np.abs(out - whole).max() / whole.max():.0e}"
        )


if __name__ == "__main__":
    main()
