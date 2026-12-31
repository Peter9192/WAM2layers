"""Our own `advect`, and a complete run for Eiffel, against the version with faces."""

import time

import numpy as np
import xarray as xr

import wam2layers

print(wam2layers.__file__)
from grid import Grid, upwind_matrix
from grid import advect_layers as advect
from scipy.sparse import csr_array
from scipy.sparse.linalg import splu

from wam2layers import tracking as T


class Rows:  # the same grid, only the faces between neighbours in rows and columns
    def __init__(s, ny, nx, periodic):
        c = np.arange(ny * nx).reshape(ny, nx)
        w, e = c[:, :-1].ravel(), c[:, 1:].ravel()
        if periodic:
            w, e = np.r_[w, c[:, -1]], np.r_[e, c[:, 0]]
        s.nx_faces = len(w)
        s.first = np.r_[w, c[1:].ravel()]  # south to north: positive is northward
        s.second = np.r_[e, c[:-1].ravel()]
        m = len(s.first)
        f = np.arange(m)
        s.area = np.ones(ny * nx)
        s.receive = csr_array(
            (np.r_[np.ones(m), -np.ones(m)], (np.r_[s.second, s.first], np.r_[f, f])),
            (ny * nx, m),
        )

    add_up = Grid.add_up

    def flow(s, east, north):  # in kg per cell, as our Interval has it
        v = np.empty((len(east), len(s.first)))
        k = s.nx_faces
        v[:, :k] = (east[:, s.first[:k]] + east[:, s.second[:k]]) / 2
        v[:, k:] = (north[:, s.first[k:]] + north[:, s.second[k:]]) / 2
        return v


rng = np.random.default_rng(1)
for periodic in (False, True):
    sh = (2, 121, 321)
    fr, e, n = rng.random(sh), rng.normal(size=sh), rng.normal(size=sh)
    g = Rows(121, 321, periodic)
    fl = lambda a: a.reshape(2, -1)
    a = T.advect(fr, e, n, periodic)
    b = advect(fl(fr), g.flow(fl(e), fl(n)), g).reshape(sh)
    print(
        "periodic", periodic, "largest difference", abs(a - b).max(), "of", abs(a).max()
    )
flow = g.flow(fl(e), fl(n))


def clock(f, k=100):
    t = [0] * 3
    for r in range(3):
        s = time.perf_counter()
        for _ in range(k):
            f()
        t[r] = (time.perf_counter() - s) / k * 1e3
    return min(t)


print(
    f"ours {clock(lambda: T.advect(fr, e, n, True)):.2f} ms, faces {clock(lambda: advect(fl(fr), g.flow(fl(e), fl(n)), g)):.2f} ms, "
    f"faces with flow known {clock(lambda: advect(fl(fr), flow, g)):.2f} ms"
)


def by_layer(f):
    out = []
    for one, fw in zip(f, flow):
        moves = np.maximum(fw, 0) * one[g.first] + np.minimum(fw, 0) * one[g.second]
        out.append(g.receive @ moves)
    return np.stack(out)


print(
    f"faces, per layer {clock(lambda: by_layer(fl(fr))):.2f} ms, same {np.allclose(by_layer(fl(fr)), advect(fl(fr), flow, g))}; make a matrix {clock(lambda: [upwind_matrix(flow[i], g) for i in (0, 1)], 5):.1f} ms"
)
M = [upwind_matrix(flow[i], g) for i in (0, 1)]
print(
    f"as matrix, once made {clock(lambda: [M[i] @ fl(fr)[i] for i in (0, 1)]):.2f} ms; difference {max(abs(M[i] @ fl(fr)[i] - advect(fl(fr), flow, g)[i]).max() for i in (0, 1)):.1e}"
)

# A complete run: one day of Eiffel, once with our advect and once with faces
from wam2layers.io import read_input
from wam2layers.utils.calendar import as_cftime

t0, t1 = (as_cftime(d, "standard") for d in ("2021-07-14", "2021-07-15"))
ds = read_input(
    "output-eiffel/preprocessed_data/{date}_fluxes_storages.nc", t0, t1
).load()
region = xr.zeros_like(ds.precip.isel(time=0, drop=True))
region.loc[dict(latitude=slice(52, 49), longitude=slice(4, 8.75))] = 1
tags = T.create_tags(region, ds, "2021-07-14", "2021-07-15")


def go(**k):
    s = time.perf_counter()
    o = T.track(ds, rain=tags, timestep=480, **k)
    return o, time.perf_counter() - s


go()
a, ta = go()
old = T.advect
gg = Rows(*region.shape, False)


def faces(fr, e, n, periodic):
    q = fr.shape
    return advect(
        fr.reshape(2, -1), gg.flow(e.reshape(2, -1), n.reshape(2, -1)), gg
    ).reshape(q)


T.advect = faces
b, tb = go()
T.advect = old
print(
    f"Eiffel, 1 day: found {float(a.found.sum()):.4f} and {float(b.found.sum()):.4f}, largest difference {max(float(abs(a[v] - b[v]).max()) for v in ('found', 'left_domain', 'lost', 'in_atmosphere')):.1e} mm; {ta:.2f} s and {tb:.2f} s"
)

# Implicit: one large step, without a limit on the wind
iv = T.get_interval(ds, 12)
q = lambda x: x.reshape(2, -1)
F = gg.flow(q(iv["eastward"]), q(iv["northward"]))
w = q(iv["start"])[0]
A = upwind_matrix(F[0], gg)
f0 = q(np.broadcast_to(region.values, (2,) + region.shape).copy())[0]
s = time.perf_counter()
# keep fraction * new water; new water follows from the same flow, so all stays between 0 and 1
w1 = w + A @ np.ones_like(w)
import scipy.sparse as sp

lhs = sp.diags_array(w1) - A
x = splu(sp.csc_array(lhs)).solve(f0 * w)
print(
    f"implicit, one step of an hour: {time.perf_counter() - s:.2f} s, kept {(x * w1).sum() / (f0 * w).sum() - 1:+.1e}, range {x.min():.1e} to {x.max():.3f}; largest Courant {float((abs(F[0]) @ abs(gg.receive).T / 2 / w).max()):.2f}, water after step positive: {bool((w1 > 0).all())}"
)

big = Rows(1069, 1069, False)
fb = rng.random((2, 1069**2))
wb = rng.normal(size=(2, len(big.first)))
q3 = (2, 1069, 1069)
ee, nn = rng.normal(size=q3), rng.normal(size=q3)
print(
    f"grid of CERRA, 1.14 million cells: ours {clock(lambda: T.advect(fb.reshape(q3), ee, nn), 2):.0f} ms, faces with flow known {clock(lambda: advect(fb, wb, big), 2):.0f} ms"
)
