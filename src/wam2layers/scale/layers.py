"""From raw data on many levels to two layers, for one time.

`main` adds the surface, the top and the layer boundary as extra levels, sorts them for
every cell, interpolates and masks: about ten arrays with all levels. Here each column is
walked through once from top to bottom, adding up as we go. No memory per level is
needed, and the result is the same.
"""

import numpy as np
from numba import njit, prange

from wam2layers.scale.kernel import E, FIELDS, FX, FY, LOWER, P, S, UPPER

GRAVITY = 9.80665

pjit = njit(cache=True, error_model="numpy", parallel=True)


def two_layers(raw: dict, boundary) -> np.ndarray:
    """Integrate vertically. Returns (field, lat, lon), in the order of FIELDS.

    raw: q, u, v (level, lat, lon) and precip, evap, optionally tcw (total water), and
      - on pressure levels: p (Pa, top to bottom) and ps, qs, us, vs at the surface;
        boundary is (factor, offset): pressure = factor * ps + offset
      - on model levels: dp (level, lat, lon), and boundary is the number of levels
        in the upper layer
    """
    ny, nx = raw["precip"].shape
    out = np.zeros((len(FIELDS), ny, nx), "f4")
    out[P], out[E] = raw["precip"], raw["evap"]
    tcw = raw.get("tcw")
    has_tcw = tcw is not None
    tcw = tcw if has_tcw else np.zeros((ny, nx), "f4")
    q, u, v = (np.ascontiguousarray(raw[name], "f4") for name in "quv")
    if "dp" in raw:
        _model_levels(out, q, u, v, raw["dp"], tcw, has_tcw, boundary)
    else:
        surface = (np.ascontiguousarray(raw[n], "f8") for n in ("ps", "qs", "us", "vs"))
        p = np.asarray(raw["p"], "f8")
        assert (np.diff(p) > 0).all(), "levels should go from top to bottom"
        _pressure_levels(out, q, u, v, p, *surface, tcw, has_tcw, *boundary)
    return out


@pjit
def _pressure_levels(out, q, u, v, p, ps, qs, us, vs, tcw, has_tcw, factor, offset):
    nz, ny, nx = q.shape
    for j in prange(ny):
        for i in range(nx):
            surface = ps[j, i]
            split = factor * surface + offset
            water = np.zeros(2)
            east = np.zeros(2)
            north = np.zeros(2)
            # Top of the atmosphere: dry, with the wind of the highest level
            p0, q0, u0, v0 = 0.0, 0.0, float(u[0, j, i]), float(v[0, j, i])
            for k in range(nz + 1):
                if k < nz and p[k] < surface:
                    p1, q1, u1, v1 = p[k], q[k, j, i], u[k, j, i], v[k, j, i]
                else:
                    p1, q1, u1, v1 = surface, qs[j, i], us[j, i], vs[j, i]
                # The piece between two levels; in two parts if the boundary is inside
                if p0 < split < p1:
                    f = (split - p0) / (p1 - p0)
                    qm, um = q0 + f * (q1 - q0), u0 + f * (u1 - u0)
                    vm = v0 + f * (v1 - v0)
                    _add(water, east, north, UPPER, split - p0, q0, qm, u0, um, v0, vm)
                    _add(water, east, north, LOWER, p1 - split, qm, q1, um, u1, vm, v1)
                else:
                    layer = UPPER if p1 <= split else LOWER
                    _add(water, east, north, layer, p1 - p0, q0, q1, u0, u1, v0, v1)
                if p1 == surface:
                    break
                p0, q0, u0, v0 = p1, q1, u1, v1
            _store(out, j, i, water, east, north, tcw[j, i], has_tcw)


@pjit
def _model_levels(out, q, u, v, dp, tcw, has_tcw, n_upper):
    nz, ny, nx = q.shape
    for j in prange(ny):
        for i in range(nx):
            water, east, north = np.zeros(2), np.zeros(2), np.zeros(2)
            for k in range(nz):
                layer = UPPER if k < n_upper else LOWER
                w = q[k, j, i] * dp[k, j, i] / GRAVITY
                water[layer] += w
                east[layer] += w * u[k, j, i]
                north[layer] += w * v[k, j, i]
            _store(out, j, i, water, east, north, tcw[j, i], has_tcw)


@njit(cache=True, inline="always")
def _add(water, east, north, layer, dp, q0, q1, u0, u1, v0, v1):
    w = 0.5 * (q0 + q1) * dp / GRAVITY
    water[layer] += w
    east[layer] += w * 0.5 * (u0 + u1)
    north[layer] += w * 0.5 * (v0 + v1)


@njit(cache=True, inline="always")
def _store(out, j, i, water, east, north, tcw, has_tcw):
    # Total column water also has clouds, so scale everything to that if we know it
    scale = tcw / (water[0] + water[1]) if has_tcw else 1.0
    for layer in (UPPER, LOWER):
        out[S + layer, j, i] = water[layer] * scale
        out[FX + layer, j, i] = east[layer] * scale
        out[FY + layer, j, i] = north[layer] * scale
