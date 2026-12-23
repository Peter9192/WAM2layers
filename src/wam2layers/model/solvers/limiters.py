"""Upwind with a limited second-order correction (TVD): minmod, van Leer, MC, superbee."""

import numpy as np

from wam2layers.model.grid import net_outflow
from wam2layers.model.solvers.upwind import upwind_values

# How much of the Lax-Wendroff correction to use, from the ratio r of the upwind and
# the downwind difference. All are 0 at a peak or a dip (r <= 0), and 1 where s changes
# linearly (r = 1). Used by limited_advection.
LIMITERS = {
    "minmod": lambda r: np.clip(r, 0, 1),
    "van_leer": lambda r: (r + abs(r)) / (1 + abs(r)),
    "mc": lambda r: np.maximum(0, np.minimum(np.minimum(2 * r, (1 + r) / 2), 2)),
    "superbee": lambda r: np.maximum(
        0, np.maximum(np.minimum(2 * r, 1), np.minimum(r, 2))
    ),
}


def limited_correction(s, flux, mass, dt, axis, limiter):
    """Return what a second-order scheme adds to the upwind value at each face.

    Lax-Wendroff adds half the difference between the downwind and the upwind cell,
    times 1 - C, the part that doesn't leave the upwind cell in this step. That makes
    it second order, but it overshoots where s changes abruptly. A flux limiter
    compares this difference with the one upwind, and reduces the correction where they
    differ, down to 0 at a peak or a dip. So no new extremes appear (TVD).

    Arguments:
        s: the value in each cell, [..., M, N]
        flux: the flux through the face to the next cell along this axis, in kg/s,
            positive towards the next cell: east, or south
        mass: the moisture in each cell, in kg
        dt: timestep in seconds
        axis: -1 for the faces to the east, -2 for the faces to the south
        limiter: one of LIMITERS
    """
    next_, previous, after_next = (np.roll(s, k, axis) for k in (-1, 1, -2))
    forward = flux > 0
    upwind = np.where(forward, s, next_)
    downwind = np.where(forward, next_, s)
    further_upwind = np.where(forward, previous, after_next)
    # Moving east-west first can leave a cell exactly empty; nothing leaves it then
    upwind_mass = np.where(forward, mass, np.roll(mass, -1, axis))
    courant = abs(flux) * dt / np.where(upwind_mass > 0, upwind_mass, np.inf)
    difference = downwind - upwind
    r = (upwind - further_upwind) / np.where(difference == 0, 1, difference)
    return 0.5 * np.maximum(1 - courant, 0) * LIMITERS[limiter](r) * difference


def limited_advection(s, fx, fy, mass, dt, limiter) -> np.ndarray:
    """Return the net inflow of s into each grid cell, with a flux limiter.

    Like upwind (see horizontal_advection), but the value of s at each side of a cell
    gets a limited second-order correction, see limited_correction.

    The correction works along one direction at a time. Applied at the same time in
    both directions, it misses the part of the transport that goes diagonally, through
    the corner of a cell: a round blob in a diagonal wind became stretched across the
    wind. So s moves east-west first, and then north-south from the result
    (dimensional splitting).

    Why this is not an option of horizontal_advection: with the correction set to 0,
    this is split upwind, which differs slightly from the unsplit upwind there. Kept
    apart, the default stays exactly as it was, and doesn't need mass and dt.

    Arguments:
        s: array of shape [..., M, N], with latitude decreasing along M
        fx: eastward flux through the east side of each cell, [..., M, N]
        fy: northward flux through the south side of each cell, [..., M, N]
        mass: the moisture in each cell in kg, [..., M, N]
        dt: timestep in seconds
        limiter: one of LIMITERS
    """
    # East-west: the tracked moisture, and all moisture, after this part of the step
    sx, _ = upwind_values(fx, fy, s)
    sx = sx + limited_correction(s, fx, mass, dt, -1, limiter)
    tracked = s * mass - dt * net_outflow(fx * sx, 0 * fy)
    mass_x = mass - dt * net_outflow(fx, 0 * fy)
    s_x = tracked / np.where(mass_x > 0, mass_x, 1)

    # North-south, from there
    _, sy = upwind_values(fx, fy, s_x)
    sy = sy + limited_correction(s_x, -fy, mass_x, dt, -2, limiter)
    tracked = tracked - dt * net_outflow(0 * fx, fy * sy)
    return (tracked - s * mass) / dt
