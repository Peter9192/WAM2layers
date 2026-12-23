"""One time step of the model, for one or many tracers.

The step has two parts:

1. `winds` prepares everything that is the same for all tracers: it interpolates the
   two-layer data in time, limits the horizontal fluxes and calculates the vertical flux.
2. `move` moves one tracer. A tracer is water with one label, for instance "rain in the
   Rhine basin in July 2021".

So 50 regions need part 1 only once. The equations are those of `tracking/core.py`,
`backtrack.py` and `forwardtrack.py`. They are written as loops over the cells of one row,
because numba can compile that to code that goes through memory once instead of once per
operator. Rows are independent, so they can be spread over threads, and because nothing
is summed over rows the answer doesn't depend on the number of threads.

Arrays have one extra column on both sides (ghost cells): zero for a region, or a copy of
the other side for a globe. That way the inner loops need no special cases.
Backward tracking is the same as forward tracking with the winds reversed (`sign`);
only the sources and sinks differ.
"""

import numpy as np
from numba import njit, prange

UPPER, LOWER = 0, 1
# Order of the fields in the two-layer data
FIELDS = (
    ["fx_upper", "fx_lower", "fy_upper", "fy_lower"]
    + ["s_upper", "s_lower"]
    + ["precip", "evap"]
)
FX, FY, S, P, E = 0, 2, 4, 6, 7

jit = njit(cache=True, error_model="numpy")
pjit = njit(cache=True, error_model="numpy", parallel=True)


class Work:
    """Memory that is used again in every step."""

    def __init__(self, ny, nx, dtype="f8"):
        def array(*shape):
            return np.zeros(shape, dtype)

        self.fx = array(2, ny, nx + 2)  # fluxes at cell centres, limited (kg/s)
        self.fy = array(2, ny, nx + 2)
        self.s0 = array(2, ny, nx + 2)  # storages at the start of the step (kg/m2)
        self.s1 = array(2, ny, nx + 2)  # ... and at the end; t0 < t1, always
        self.fxe = array(2, ny, nx + 2)  # fluxes through the eastern face of each cell
        self.fyn = array(2, ny + 1, nx + 2)  # ... and through the northern face
        self.fz = array(ny, nx + 2)  # vertical flux, positive down (kg/m2/s)
        self.precip = array(ny, nx + 2)
        self.evap = array(ny, nx + 2)
        self.ratio = array(2, ny, nx + 2)  # tracked part of the storage, per tracer


def winds(
    work, at_start, halfway, at_end, area, dx, dy, dt, kvf, sign, periodic, old_fz
):
    """Fill `work` with the fields for one step, and return the part of the cells where
    the horizontal fluxes were limited.

    at_start, halfway, at_end: (before, after, weight) for t0, th and t1: two-layer data
        (field, lat, lon) at the input times around that moment, and the weight of
        `after`. The three can differ: a step can pass an input time.
    old_fz: repeat the bugs of `main` in the vertical flux, to compare with it
    """
    w = work
    limited = _interpolate_and_limit(
        w.fx, w.fy, w.s0, w.s1, w.precip, w.evap,
        *at_start, *halfway, *at_end, area, dx, dy, dt, sign, periodic,
    )  # fmt: skip
    _faces_and_vertical_flux(
        w.fxe, w.fyn, w.fz, w.fx, w.fy, w.s0, w.s1, w.precip, w.evap,
        area, dt, kvf, periodic, old_fz,
    )  # fmt: skip
    return limited.sum() / (2 * w.precip.shape[0] * (w.precip.shape[1] - 2))


@pjit
def _interpolate_and_limit(
    fx, fy, s0, s1, precip, evap,
    before0, after0, w0, before, after, w, before1, after1, w1,
    area, dx, dy, dt, sign, periodic,
):  # fmt: skip
    ny, nx = precip.shape[0], precip.shape[1] - 2
    limited = np.zeros(ny, "i8")
    for j in prange(ny):
        for k in range(2):
            _interpolate(s0[k, j], before0[S + k, j], after0[S + k, j], w0)
            _interpolate(s1[k, j], before1[S + k, j], after1[S + k, j], w1)
            _interpolate(fx[k, j], before[FX + k, j], after[FX + k, j], w)
            _interpolate(fy[k, j], before[FY + k, j], after[FY + k, j], w)

            # In one step, at most half of the water in a cell may leave, divided over
            # x and y in proportion to the flux. (This also is fine without any wind.)
            start = s0[k, j] if sign > 0 else s1[k, j]
            for i in range(1, nx + 1):
                x, y = fx[k, j, i] * dy, fy[k, j, i] * dx[j]
                total = (abs(x) + abs(y)) * dt
                room = 0.5 * start[i] * area[j]
                factor = room / total if total > room else 1.0
                limited[j] += factor < 1.0
                fx[k, j, i], fy[k, j, i] = x * factor, y * factor
        _interpolate(precip[j], before[P, j], after[P, j], w)
        _interpolate(evap[j], before[E, j], after[E, j], w)
        if periodic:
            for k in range(2):
                for row in (fx[k, j], fy[k, j], s0[k, j], s1[k, j]):
                    row[0], row[-1] = row[nx], row[1]
    return limited


@njit(cache=True, inline="always")
def _interpolate(row, before, after, weight):
    """Fill a row with ghost cells from two rows without."""
    for i in range(len(before)):
        row[i + 1] = before[i] + weight * (after[i] - before[i])


@pjit
def _faces_and_vertical_flux(
    fxe, fyn, fz, fx, fy, s0, s1, precip, evap, area, dt, kvf, periodic, old_fz
):
    ny, nx = precip.shape[0], precip.shape[1] - 2
    wrap = periodic and not old_fz
    for j in prange(ny):
        # Fluxes through the faces. In a region, the outer cells are only there to
        # catch the water that leaves: nothing moves along the edge.
        first, last = (0, nx + 1) if periodic else (1, nx)
        inside = 0 < j < ny - 1
        for k in range(2):
            for i in range(first, last):
                fxe[k, j, i] = 0.5 * (fx[k, j, i] + fx[k, j, i + 1]) if inside else 0.0
            if j > 0:
                first_y, last_y = (1, nx + 1) if periodic else (2, nx)
                for i in range(first_y, last_y):
                    fyn[k, j, i] = 0.5 * (fy[k, j - 1, i] + fy[k, j, i])

        # The vertical flux closes the water balance of both layers: what is missing
        # (or too much) is divided over the layers in proportion to their storage.
        north, south = max(j - 1, 0), min(j + 1, ny - 1)
        per_y = 1.0 / (south - north)
        per_area = 1.0 / area[j]
        # In main, rain and evaporation are divided by the area, although they are
        # already per m2.
        source = per_area if old_fz else 1.0
        for i in range(1, nx + 1):
            west, east = i - 1, i + 1
            if not wrap:
                west, east = max(west, 1), min(east, nx)
            per_x = 1.0 / (east - west)
            upper = (s0[UPPER, j, i] + s1[UPPER, j, i]) / 2
            lower = (s0[LOWER, j, i] + s1[LOWER, j, i]) / 2
            total = upper + lower
            out_upper = (fx[UPPER, j, east] - fx[UPPER, j, west]) * per_x - (
                fy[UPPER, south, i] - fy[UPPER, north, i]
            ) * per_y
            out_lower = (fx[LOWER, j, east] - fx[LOWER, j, west]) * per_x - (
                fy[LOWER, south, i] - fy[LOWER, north, i]
            ) * per_y
            rest_upper = (s1[UPPER, j, i] - s0[UPPER, j, i]) + dt * (
                out_upper * per_area + precip[j, i] * upper / total * source
            )
            rest_lower = (s1[LOWER, j, i] - s0[LOWER, j, i]) + dt * (
                out_lower * per_area
                + (precip[j, i] * lower / total - evap[j, i]) * source
            )
            share = s1[LOWER, j, i] / (s1[LOWER, j, i] + s1[UPPER, j, i])
            z = rest_lower - share * (rest_upper + rest_lower)
            limit = min(upper, lower) / (kvf + 1.0)
            fz[j, i] = max(-limit, min(limit, z)) / dt


def move(work, water, totals, mask, area, dt, kvf, sign, periodic):
    """Move one tracer.

    water: tracked water (layer, lat, lon), changed in place
    totals: sums since the last output, changed in place (see TOTALS)
    mask: where to tag, or zeros if nothing is tagged now
    """
    w = work
    start, end = (w.s0, w.s1) if sign > 0 else (w.s1, w.s0)
    _ratio(w.ratio, water, start, periodic)
    _move(
        water, totals, mask, w.ratio, start, end, w.fxe, w.fyn, w.fz, w.precip, w.evap,
        area, dt, kvf, sign, periodic,
    )  # fmt: skip


@pjit
def _ratio(ratio, water, start, periodic):
    _, ny, nx = water.shape
    for j in prange(ny):
        for k in range(2):
            for i in range(nx):
                ratio[k, j, i + 1] = min(water[k, j, i] / start[k, j, i + 1], 1.0)
            if periodic:
                ratio[k, j, 0], ratio[k, j, -1] = ratio[k, j, nx], ratio[k, j, 1]


@pjit
def _move(
    water, totals, mask, ratio, start, end, fxe, fyn, fz, precip, evap,
    area, dt, kvf, sign, periodic,
):  # fmt: skip
    """Totals are, in this order (forward / backward):

    0 tagged evaporation / tagged precipitation
    1 tracked precipitation from the upper layer / not used
    2 tracked precipitation from the lower layer / tracked evaporation
    3 losses: water that left the region, or didn't fit
    4 gains: water added to repair negative storages
    """
    _, ny, nx = water.shape
    for j in prange(ny):
        edge_row = j == 0 or j == ny - 1
        per_area = 1.0 / area[j]
        for i in range(1, nx + 1):
            ru, rl = ratio[UPPER, j, i], ratio[LOWER, j, i]

            # Vertical exchange, positive down
            f = sign * fz[j, i]
            down = (f * ru if f >= 0 else f * rl) + kvf * abs(f) * (ru - rl)

            # Sources and sinks
            su, sl = start[UPPER, j, i], start[LOWER, j, i]
            rain_upper = precip[j, i] * su / (su + sl)
            rain_lower = precip[j, i] * sl / (su + sl)
            tag = mask[j, i - 1]
            if sign > 0:
                in_upper, in_lower = 0.0, tag * evap[j, i]
                out_upper, out_lower = rain_upper * ru, rain_lower * rl
            else:
                in_upper, in_lower = tag * rain_upper, tag * rain_lower
                out_upper, out_lower = 0.0, evap[j, i] * rl

            upper = water[UPPER, j, i - 1] + dt * (
                _advection(ratio[UPPER], fxe[UPPER], fyn[UPPER], j, i, ny, sign)
                * per_area
                - down
                + in_upper
                - out_upper
            )
            lower = water[LOWER, j, i - 1] + dt * (
                _advection(ratio[LOWER], fxe[LOWER], fyn[LOWER], j, i, ny, sign)
                * per_area
                + down
                + in_lower
                - out_lower
            )

            # Water that reaches the edge is gone
            lost = 0.0
            if edge_row or (not periodic and (i == 1 or i == nx)):
                lost = upper + lower
                upper = lower = 0.0

            # Tracked water can't be more than all water: move the rest to the other
            # layer, and what doesn't fit there either is lost.
            max_upper, max_lower = end[UPPER, j, i], end[LOWER, j, i]
            over_upper = max(0.0, upper - max_upper)
            over_lower = max(0.0, lower - max_lower)
            upper = upper - over_upper + over_lower
            lower = lower - over_lower + over_upper
            gained = max(0.0, -upper) + max(0.0, -lower)
            upper, lower = max(upper, 0.0), max(lower, 0.0)
            lost += max(0.0, upper - max_upper) + max(0.0, lower - max_lower)
            water[UPPER, j, i - 1] = min(upper, max_upper)
            water[LOWER, j, i - 1] = min(lower, max_lower)

            totals[0, j, i - 1] += dt * (in_upper + in_lower)
            totals[1, j, i - 1] += dt * out_upper
            totals[2, j, i - 1] += dt * out_lower
            totals[3, j, i - 1] += lost
            totals[4, j, i - 1] += gained


@njit(cache=True, error_model="numpy", inline="always")
def _advection(ratio, fxe, fyn, j, i, ny, sign):
    """Water that flows in minus water that flows out, with the ratio of the cell where
    it comes from (donor cell, or upwind)."""
    w, e = sign * fxe[j, i - 1], sign * fxe[j, i]
    n, s = sign * fyn[j, i], sign * fyn[j + 1, i]
    here = ratio[j, i]
    north = ratio[max(j - 1, 0), i]
    south = ratio[min(j + 1, ny - 1), i]
    from_west = w * ratio[j, i - 1] if w > 0 else w * here
    to_east = e * here if e > 0 else e * ratio[j, i + 1]
    to_north = n * here if n > 0 else n * north
    from_south = s * south if s > 0 else s * here
    return from_west - to_east + from_south - to_north
