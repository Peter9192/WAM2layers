"""The scheme of `main`, with a switch for every ingredient.

With all switches at their default this gives the same answer as `wam2layers track`
(checked in tests/numerics). By turning one switch at a time we see what each one does.
"""

import numpy as np
from numba import njit

from wam2layers.numerics.case import MAIN_DEGREE, Case


@njit(cache=True)
def _limit_fluxes(fx, fy, sa, dt):
    """`stabilize_fluxes`: |fx| + |fy| moves at most half of the water in a step."""
    for k, j, i in np.ndindex(fx.shape):
        x, y = abs(fx[k, j, i]) * dt, abs(fy[k, j, i]) * dt
        if x + y > 0.5 * sa[k, j, i]:
            factor = 0.5 * sa[k, j, i] / (x + y)
            fx[k, j, i] *= factor
            fy[k, j, i] *= factor


@njit(cache=True)
def _step(m, u, v, s0, s1, evap, precip, tag, area, dt, kvf, backward, opts, out):
    """One step of main for two layers. m: tagged water [kg m-2]. u, v: [kg s-1]."""
    bug_area, limit_fz, clip = opts
    _, ny, nx = m.shape
    start, target = (s1, s0) if backward else (s0, s1)
    sign = -1.0 if backward else 1.0
    rho = m / start
    if clip:
        rho = np.minimum(rho, 1.0)
    for j in range(1, ny - 1):
        a = area[j]
        pe = 1.0 / a if bug_area else 1.0  # the known bug of main
        for i in range(1, nx - 1):
            mean = 0.5 * (s0[:, j, i] + s1[:, j, i])
            part = mean / mean.sum()
            # Vertical flux [kg m-2 per step], positive downward
            residual = np.empty(2)
            flow = np.zeros(2)
            for k in range(2):
                w, e = u[k, j, i], u[k, j, i + 1]
                n, z = v[k, j, i], v[k, j + 1, i]
                residual[k] = s1[k, j, i] - s0[k, j, i]
                residual[k] += dt * ((e - w + z - n) / a + precip[j, i] * part[k] * pe)
                # Donor cell
                w, e, n, z = sign * w, sign * e, sign * n, sign * z
                flow[k] = (
                    w * (rho[k, j, i - 1] if w > 0 else rho[k, j, i])
                    - e * (rho[k, j, i] if e > 0 else rho[k, j, i + 1])
                    + n * (rho[k, j - 1, i] if n > 0 else rho[k, j, i])
                    - z * (rho[k, j, i] if z > 0 else rho[k, j + 1, i])
                ) * dt / a  # fmt: skip
            residual[1] -= dt * evap[j, i] * pe
            fz = residual[1] - s1[1, j, i] / s1[:, j, i].sum() * residual.sum()
            out[5, j, i] += residual.sum()
            if limit_fz:
                limit = mean.min() / (kvf + 1)
                fz = min(max(fz, -limit), limit)
            fz *= sign
            up, low = rho[0, j, i], rho[1, j, i]
            exchange = fz * (up if fz >= 0 else low) + kvf * abs(fz) * (up - low)
            p = dt * precip[j, i] * start[:, j, i] / start[:, j, i].sum()
            e = dt * evap[j, i]
            if backward:
                source_up, source_low = tag[j, i] * p[0], tag[j, i] * p[1]
                sink_up, sink_low = 0.0, e * low
            else:
                source_up, source_low = 0.0, tag[j, i] * e
                sink_up, sink_low = p[0] * up, p[1] * low
            m[0, j, i] += flow[0] - exchange + source_up - sink_up
            m[1, j, i] += flow[1] + exchange + source_low - sink_low
            out[0, j, i] += sink_up + sink_low
            out[1, j, i] += source_up + source_low
    # What reaches the edge is lost
    for j in range(ny):
        for i in range(nx):
            if 0 < j < ny - 1 and 0 < i < nx - 1:
                continue
            for k in range(2):
                for face, inner in (
                    (u[k, j, i] if i == nx - 1 else 0.0, (j, i - 1)),
                    (-u[k, j, i + 1] if i == 0 else 0.0, (j, i + 1)),
                    (v[k, j, i] if j == ny - 1 else 0.0, (j - 1, i)),
                    (-v[k, j + 1, i] if j == 0 else 0.0, (j + 1, i)),
                ):
                    if sign * face > 0:
                        out[2, j, i] += (
                            sign * face * rho[k, inner[0], inner[1]] * dt / area[j]
                        )
            m[:, j, i] = 0.0
    if not clip:
        return
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            over = np.maximum(0.0, m[:, j, i] - target[:, j, i])
            m[0, j, i] += over[1] - over[0]
            m[1, j, i] += over[0] - over[1]
            for k in range(2):
                if m[k, j, i] < 0:
                    out[3, j, i] -= m[k, j, i]
                    m[k, j, i] = 0.0
                if m[k, j, i] > target[k, j, i]:
                    out[4, j, i] += m[k, j, i] - target[k, j, i]
                    m[k, j, i] = target[k, j, i]


OUT = ["track", "tagged", "edge", "gains", "clipped", "residual"]


def track_main(
    case: Case,
    timestep=None,
    bug_area=True,  # E and P divided by the area in the vertical flux
    wind_limit=True,  # True, False, or the time step [s] that the limit is based on
    limit_fz=True,
    clip=True,
    rain_by_interval=False,
    main_geometry=True,
    m0=None,
):
    """Track like main. Returns a dict of accumulated fields [kg m-2] and the last state.

    Without `wind_limit`, choose a time step that is short enough: main has no other
    protection against wind that crosses more than one cell per step.
    """
    dt = timestep or case.timestep
    if case.periodic:
        raise NotImplementedError("Periodic boundaries: use wam2layers.tracking itself")
    area = case.area
    limit_dt = dt if wind_limit is True else float(wind_limit)
    cell_area = area[None, :, None]
    lengths = _center_lengths(case)
    m = np.zeros(case.s.shape[1:]) if m0 is None else np.array(m0, dtype=float)
    out = np.zeros((len(OUT),) + m.shape[1:])
    for t0, t1 in case.steps(dt):
        s0, s1 = case.at("s", t0), case.at("s", t1)
        th = 0.5 * (t0 + t1)
        fx, fy = case.at("fx", th), case.at("fy", th)
        if limit_dt:
            start = s1 if case.backward else s0
            fx, fy = fx * lengths[0], fy * lengths[1]
            _limit_fluxes(fx, fy, start * cell_area, limit_dt)
            fx, fy = fx / lengths[0], fy / lengths[1]
        u, v = case.face_fluxes(fx, fy, main_geometry)
        p, e = case.rain_and_evap(th, rain_by_interval)
        tag = case.tag if case.is_tagged(t0, t1) else np.zeros_like(case.tag)
        opts = (bug_area, limit_fz, clip)
        _step(m, u, v, s0, s1, e, p, tag, area, dt, case.kvf, case.backward, opts, out)
    return dict(zip(OUT, out)) | {"m": m}


def _center_lengths(case):
    """Length of the sides of the cells, as in main: dy, and dx per latitude."""
    dlon, dlat = abs(case.lon[1] - case.lon[0]), abs(case.lat[1] - case.lat[0])
    half = 0.5 * dlon
    dx = np.cos(np.radians(case.lat + half)) + np.cos(np.radians(case.lat - half))
    return dlat * MAIN_DEGREE, (0.5 * dx * dlon * MAIN_DEGREE)[:, None]
