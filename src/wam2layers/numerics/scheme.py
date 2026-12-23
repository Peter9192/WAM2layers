"""A better scheme for the same equations (docs/right_answer/equations.md), for any number of layers.

How a step works:

1. The vertical flux and the residual of the water balance follow from the input, once per
   (outer) step, on the original grid.
2. The step is divided into as many equal substeps as the wind needs, instead of limiting the wind.
3. In each substep we move water in x, then in y, then vertically, and in reverse order in the next
   one: the error of doing one after the other then largely cancels. We move the total water along
   with the tagged water, so a uniform tagged fraction stays uniform.
4. x and y: flux at a face from a third-order interpolation, limited so that no new extremes
   appear. `order=1` gives the donor cell scheme of main.
5. Vertical: mixing, sources and sinks together, implicit (second order; it goes towards first
   order only in cells where that would give negative water).

Units in this module: kg per cell, and kg per substep. Directions: x east, y south, z down.
"""

import numpy as np
from numba import njit, prange

from wam2layers.numerics.case import Case

OUT = ["track", "tagged", "edge", "residual"]


@njit(cache=True)
def vertical_flux(u, v, w0, w1, evap, rain):
    """Close the water balance (equation 1). rain: per layer.

    Returns the net downward flux through the interfaces [layer - 1, y, x], and the
    residual per layer (positive: the input gains water that nothing explains).
    """
    nz, ny, nx = w0.shape
    fz = np.zeros((nz - 1, ny, nx))
    residual = np.zeros((nz, ny, nx))
    for j in range(ny):
        for i in range(nx):
            part = w0[:, j, i] + w1[:, j, i]
            part /= part.sum()
            gain = np.empty(nz)  # what each layer gets from the layers around it, plus residual
            for k in range(nz):
                divergence = u[k, j, i + 1] - u[k, j, i] + v[k, j + 1, i] - v[k, j, i]
                gain[k] = w1[k, j, i] - w0[k, j, i] + divergence + rain[k, j, i]
            gain[nz - 1] -= evap[j, i]
            residual[:, j, i] = part * gain.sum()
            below = 0.0
            for k in range(nz - 1):
                below += residual[k, j, i] - gain[k]
                fz[k, j, i] = below
    return fz, residual


def what_leaves_with_residual(r, residual, backward):
    """Water that takes tagged water along when it leaves (or brings it, if negative).

    r: residual, positive if water disappears in the direction of tracking.
    """
    if residual == "unknown":  # in both directions: new water has no tag
        return np.maximum(r, 0)
    if (residual == "surroundings") != backward:
        return r  # the fraction doesn't change
    if residual in ("surroundings", "untagged"):
        return 0 * r  # the tagged amount doesn't change
    raise ValueError(f"unknown option {residual!r}")


@njit(cache=True)
def substeps_needed(u, v, w0, w1, limit=0.95):
    """Number of substeps such that at most `limit` of the water leaves a cell in each."""
    largest = 0.0
    nz, ny, nx = w0.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                leaves = max(u[k, j, i + 1], 0.0) - min(u[k, j, i], 0.0)
                leaves += max(v[k, j + 1, i], 0.0) - min(v[k, j, i], 0.0)
                largest = max(largest, leaves / min(w0[k, j, i], w1[k, j, i]))
    return max(1, int(np.ceil(largest / limit)))


@njit(cache=True)
def limit_outflow(u, v, w0, w1, most):
    """Let at most `most` times the water of a cell leave. Returns the limited water [kg].

    Only for cells with almost no water, next to cells with much more: the flux through a face is
    the mean of the two, and one such cell should not decide the time step of all others.
    """
    limited = 0.0
    nz, ny, nx = w0.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                leaves = max(u[k, j, i + 1], 0.0) - min(u[k, j, i], 0.0)
                leaves += max(v[k, j + 1, i], 0.0) - min(v[k, j, i], 0.0)
                allowed = most * min(w0[k, j, i], w1[k, j, i])
                if leaves <= allowed:
                    continue
                limited += leaves - allowed
                factor = allowed / leaves
                if u[k, j, i + 1] > 0:
                    u[k, j, i + 1] *= factor
                if u[k, j, i] < 0:
                    u[k, j, i] *= factor
                if v[k, j + 1, i] > 0:
                    v[k, j + 1, i] *= factor
                if v[k, j, i] < 0:
                    v[k, j, i] *= factor
    return limited


@njit(cache=True, inline="always")
def _face_value(before, upwind, downwind, c, order):
    """Fraction that moves through a face when a part c of the upwind cell moves.

    Third order in space and time (QUICKEST), with the limiter that keeps the result between the
    neighbours (Leonard's universal limiter).
    """
    step = downwind - upwind
    if order == 1 or step == 0.0:
        return upwind
    ratio = (upwind - before) / step
    if ratio <= 0.0:
        return upwind
    phi = (2.0 - c + (1.0 + c) * ratio) / 3.0
    phi = min(phi, 2.0 / (1.0 - c), 2.0 * ratio / c if c > 0 else phi)
    return upwind + 0.5 * (1.0 - c) * phi * step


@njit(cache=True, parallel=True)
def _sweep_x(m, w, u, periodic, order):
    """Move tagged (m) and total (w) water through the faces in x."""
    nz, ny, nx = m.shape
    for kj in prange(nz * ny):
        k, j = kj // ny, kj % ny
        rho = m[k, j] / w[k, j]
        flux = np.zeros(nx + 1)
        for f in range(nx + 1):
            water = u[k, j, f]
            if water == 0.0:
                continue
            step = 1 if water > 0 else -1
            up = f - 1 if water > 0 else f
            before, down = up - step, up + step
            if periodic:
                up, before, down = up % nx, before % nx, down % nx
            before = min(max(before, 0), nx - 1)
            flux[f] = water * _face_value(
                rho[before], rho[up], rho[down], abs(water) / w[k, j, up], order
            )
        for i in range(nx):
            m[k, j, i] += flux[i] - flux[i + 1]
            w[k, j, i] += u[k, j, i] - u[k, j, i + 1]


@njit(cache=True, parallel=True)
def _sweep_y(m, w, v, order):
    """Move tagged (m) and total (w) water through the faces in y."""
    nz, ny, nx = m.shape
    flux = np.zeros_like(v)
    for kf in prange(nz * (ny - 1)):
        k, f = kf // (ny - 1), kf % (ny - 1) + 1
        for i in range(nx):
            water = v[k, f, i]
            if water == 0.0:
                continue
            step = 1 if water > 0 else -1
            up = f - 1 if water > 0 else f
            before, down = min(max(up - step, 0), ny - 1), up + step
            flux[k, f, i] = water * _face_value(
                m[k, before, i] / w[k, before, i],
                m[k, up, i] / w[k, up, i],
                m[k, down, i] / w[k, down, i],
                abs(water) / w[k, up, i],
                order,
            )
    for kj in prange(nz * ny):
        k, j = kj // ny, kj % ny
        for i in range(nx):
            m[k, j, i] += flux[k, j, i] - flux[k, j + 1, i]
            w[k, j, i] += v[k, j, i] - v[k, j + 1, i]


@njit(cache=True, parallel=True)
def _vertical(m, w, target, fz, gross, source, sink, extra, outside, out):
    """Exchange between layers, sources and sinks: implicit, one column at a time.

    fz: net flux down; gross: water that is exchanged on top of that, equal in both directions.
    source: tagged water that enters; sink: total water that leaves and is booked as `track`;
    extra: total water that leaves with the residual (negative: enters, with the same fraction).
    """
    nz, ny, nx = m.shape
    for j in prange(ny):
        down, up = np.zeros(nz + 1), np.zeros(nz + 1)
        a, b, c, d = np.zeros(nz), np.zeros(nz), np.zeros(nz), np.zeros(nz)
        old = np.zeros(nz)
        for i in range(nx):
            if outside[j, i]:
                continue
            for k in range(nz - 1):
                net = fz[k, j, i]
                down[k + 1] = max(net, 0.0) + gross[k, j, i]
                up[k + 1] = max(-net, 0.0) + gross[k, j, i]
            # Second order (0.5), unless too much water leaves a layer in this substep
            implicit = 0.5
            for k in range(nz):
                leaves = down[k + 1] + up[k] + sink[k, j, i] + max(extra[k, j, i], 0.0)
                if leaves > 0:
                    implicit = max(implicit, 1.0 - w[k, j, i] / leaves)
            explicit = 1.0 - implicit
            for k in range(nz):
                old[k] = m[k, j, i] / w[k, j, i]
            for k in range(nz):
                leaves = down[k + 1] + up[k] + sink[k, j, i] + extra[k, j, i]
                d[k] = m[k, j, i] + source[k, j, i] - explicit * leaves * old[k]
                if k > 0:
                    d[k] += explicit * down[k] * old[k - 1]
                if k < nz - 1:
                    d[k] += explicit * up[k + 1] * old[k + 1]
                a[k] = -implicit * down[k]
                b[k] = target[k, j, i] + implicit * leaves
                c[k] = -implicit * up[k + 1]
            # Solve the tridiagonal system for the new fractions
            for k in range(1, nz):
                factor = a[k] / b[k - 1]
                b[k] -= factor * c[k - 1]
                d[k] -= factor * d[k - 1]
            for k in range(nz - 1, -1, -1):
                new = (d[k] - (c[k] * d[k + 1] if k < nz - 1 else 0.0)) / b[k]
                d[k] = new
                mean = implicit * new + explicit * old[k]
                out[0, j, i] += sink[k, j, i] * mean
                out[1, j, i] += source[k, j, i]
                out[3, j, i] += extra[k, j, i] * mean
                m[k, j, i] = new * target[k, j, i]
                w[k, j, i] = target[k, j, i]


@njit(cache=True)
def _empty_outside(m, w, target, outside, out):
    """Tagged water that reached the edge of the domain is gone."""
    nz, ny, nx = m.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if outside[j, i]:
                    out[2, j, i] += m[k, j, i]
                    m[k, j, i] = 0.0
                    w[k, j, i] = target[k, j, i]


def refine_faces(flux, n, axis):
    """Divide cells in n parts. Between two faces the flux changes linearly."""
    flux = np.moveaxis(flux, axis, -1)
    part = np.arange(n) / n
    fine = flux[..., :-1, None] * (1 - part) + flux[..., 1:, None] * part
    fine = np.concatenate([fine.reshape(flux.shape[:-1] + (-1,)), flux[..., -1:]], axis=-1)
    other = -1 if axis == -2 else -2
    return np.repeat(np.moveaxis(fine, -1, axis), n, axis=other) / n


def refine_cells(water, n):
    return np.repeat(np.repeat(water, n, axis=-1), n, axis=-2) / n**2


def coarsen(field, n):
    """Sum over blocks of n x n cells."""
    *rest, ny, nx = field.shape
    return field.reshape(*rest, ny // n, n, nx // n, n).sum(axis=(-3, -1))


def track(
    case: Case,
    timestep=None,
    order=3,
    residual="surroundings",
    refine=1,
    rain_by_interval=True,
    rain_layers="mixed",
    kvf=None,
    m0=None,
    substeps=None,
    max_substeps=12,
    mixing=None,
):
    """Track tagged water. Returns accumulated fields [kg m-2], and the last state m.

    order: 1 (donor cell) or 3 for the horizontal transport.
    residual: where water comes from (or goes to) that nothing explains, see the equations.
    refine: divide every cell in refine x refine cells, for the same flow.
    rain_layers: "mixed" (in proportion to the water), "upper" or "lower": where rain comes from.
    m0: tagged water to start with [kg m-2]. mixing: extra exchange per interface between layers [1/s]: the part of the smallest of
    the two layers that is exchanged per second.
    """
    dt = timestep or case.timestep
    kvf = case.kvf if kvf is None else kvf
    nz, ny, nx = case.s.shape[1:]
    area = case.area[:, None]
    outside = np.zeros((ny, nx), dtype=bool)
    outside[[0, -1]] = True
    if not case.periodic:
        outside[:, [0, -1]] = True
    n = refine
    outside = np.repeat(np.repeat(outside, n, axis=0), n, axis=1)
    m = np.zeros((nz, ny * n, nx * n))
    if m0 is not None:
        m[:] = m0 * area if np.shape(m0) == (nz, ny, nx) and n == 1 else m0
    out = np.zeros((len(OUT), ny * n, nx * n))
    unexplained = np.zeros((ny, nx))
    reverse_order = False
    total_substeps = 0
    limited = moved = 0.0

    for t0, t1 in case.steps(dt):
        th = 0.5 * (t0 + t1)
        w0, w1 = case.at("s", t0) * area, case.at("s", t1) * area
        u, v = case.face_fluxes(case.at("fx", th), case.at("fy", th))
        u, v = u * dt, v * dt
        flux = abs(u).sum() + abs(v).sum()
        sign = -1 if case.backward else 1  # water leaves in the direction of tracking
        u, v = sign * u, sign * v
        limited += limit_outflow(u, v, w0, w1, 0.95 * max_substeps)
        u, v = sign * u, sign * v
        moved += flux
        rain, evap = (x * dt * area for x in case.rain_and_evap(th, rain_by_interval))
        if rain_layers == "mixed":
            part = (w0 + w1) / (w0 + w1).sum(axis=0)
        else:
            part = np.zeros_like(w0)
            part[{"upper": 0, "lower": -1}[rain_layers]] = 1.0
        fz, r = vertical_flux(u, v, w0, w1, evap, part * rain)
        gross = kvf * abs(fz)
        if mixing is not None:
            smallest = np.minimum(w0[1:], w0[:-1])
            gross += np.asarray(mixing)[:, None, None] * dt * smallest
        unexplained += r.sum(axis=0)
        tag = case.tag * case.is_tagged(t0, t1)
        source, sink = np.zeros_like(w0), np.zeros_like(w0)
        if case.backward:
            u, v, fz, r, start, end = -u, -v, -fz, r, w1, w0
            source[:] = part * rain * tag
            sink[-1] = evap
        else:
            r, start, end = -r, w0, w1
            source[-1] = evap * tag
            sink[:] = part * rain
        # In the direction of tracking, r > 0 now is water that disappears
        extra = what_leaves_with_residual(r, residual, case.backward)

        if n > 1:
            u, v = refine_faces(u, n, -1), refine_faces(v, n, -2)
            start, end, source, sink, extra, fz, gross = (
                refine_cells(x, n) for x in (start, end, source, sink, extra, fz, gross)
            )
        ns = substeps or substeps_needed(u, v, start, end)
        total_substeps += ns
        u, v, fz, gross, source, sink, extra = (
            x / ns for x in (u, v, fz, gross, source, sink, extra)
        )
        w = start.copy()
        for step in range(ns):
            target = start + (end - start) * ((step + 1) / ns)
            after = target + np.diff(u, axis=2) + np.diff(v, axis=1)
            if reverse_order and _enough_water(u, v, after):
                _vertical(m, w, after, fz, gross, source, sink, extra, outside, out)
                w[:] = after
                _sweep_y(m, w, v, order)
                _sweep_x(m, w, u, case.periodic, order)
                _empty_outside(m, w, target, outside, out)
            else:
                _sweep_x(m, w, u, case.periodic, order)
                _sweep_y(m, w, v, order)
                _empty_outside(m, w, target, outside, out)
                _vertical(m, w, target, fz, gross, source, sink, extra, outside, out)
            reverse_order = not reverse_order
    fields = {name: coarsen(field, n) / area for name, field in zip(OUT, out)}
    return fields | {
        "m": coarsen(m, n) / area,
        "fine": m,
        "unexplained": unexplained / area,
        "substeps": total_substeps,
        "limited": limited / max(moved, 1.0),
    }


@njit(cache=True)
def _enough_water(u, v, w):
    """Whether less water leaves each cell than there is."""
    nz, ny, nx = w.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                leaves = max(u[k, j, i + 1], 0.0) - min(u[k, j, i], 0.0)
                leaves += max(v[k, j + 1, i], 0.0) - min(v[k, j, i], 0.0)
                if leaves >= 0.98 * w[k, j, i]:
                    return False
    return True
