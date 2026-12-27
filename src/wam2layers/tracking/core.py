"""The numerics of a single timestep.

Everything here works on plain numpy arrays, and returns new arrays without changing its
input. Arrays with both layers have shape [layer, latitude, longitude]; the lower layer
comes first.
"""

from functools import partial

import numpy as np

from wam2layers.utils.grid import get_boundary, stagger_x, stagger_y

# Functions to pad boundaries of arrays
pad_x_wrap = partial(np.pad, pad_width=((0, 0), (1, 1)), mode="wrap")
pad_y_zero = partial(
    np.pad, pad_width=((1, 1), (0, 0)), mode="constant", constant_values=0
)
pad_xy_zero = partial(np.pad, pad_width=1, mode="constant", constant_values=0)


def horizontal_advection(s, u, v, periodic_x=False) -> np.ndarray:
    """Calculate advection on a staggered grid using a donor cell scheme.

    Boundaries are padded with 0 or periodic boundaries to maintain the original
    grid size.

    The advection equation reads `grad(u*s)` where u is the velocity vector and
    s is any scalar. Using i for grid cell indices in the x direction and j for
    the y-direction (increasing northwards), the donor cell scheme reads:

    s(i-1/2) = s(i-1) if u(i-1/2) > 0
               s(i+1) otherwise
    s(j-1/2) = s(j-1) if v(j-1/2) > 0
               s(j+1) otherwise

    d(us)/dx = u(i-1/2)*s(i-1/2) - u(i+1/2)*s(i+1/2)
    d(vs)/dy = v(j-1/2)*s(j-1/2) - v(j+1/2)*s(j+1/2)

    adv(s) = d(us)/dx + d(vs)/dy

    Arguments:
        s: array of shape [M, N]. It is assumed that the grid dimensions are
            [latitude, longitude] and latitude is in decreasing order.
        u: array of shape = [M-2, N-1] or [M-2, N+1] if periodic_x = True
        v: array of shape = [M-1, N-2] or [M-1, N] if periodic_x = True

    Returns:
        array of shape [M, N]

    Examples:

        Create a simple array:
        >>> s = np.zeros((5, 5))
        >>> s[2, 2] = 1
        >>> u = np.ones((3, 4)) * .5
        >>> v = np.ones((4, 3)) * .5
        >>> s
        array([[0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 1., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.]])

        Calculate the advection for a single time step (forward)
        >>> horizontal_advection(s, u, v)
        array([[ 0. ,  0. ,  0. ,  0. ,  0. ],
               [ 0. ,  0. ,  0.5,  0. ,  0. ],
               [ 0. ,  0. , -1. ,  0.5,  0. ],
               [ 0. ,  0. ,  0. ,  0. ,  0. ],
               [ 0. ,  0. ,  0. ,  0. ,  0. ]])

        Backtracking can be done by reversing the velocities:
        >>> horizontal_advection(s, -u, -v)
        array([[ 0. ,  0. ,  0. ,  0. ,  0. ],
               [ 0. ,  0. ,  0. ,  0. ,  0. ],
               [ 0. ,  0.5, -1. ,  0. ,  0. ],
               [ 0. ,  0. ,  0.5,  0. ,  0. ],
               [ 0. ,  0. ,  0. ,  0. ,  0. ]])

    """
    # Pad boundaries with ghost cells
    if periodic_x:
        sp = pad_y_zero(pad_x_wrap(s))  # [M, N] -> [M+2, N+2]
        up = pad_y_zero(u)  # [M-2, N+1] -> [M, N+1]
        vp = pad_y_zero(v)  # [M-1, N] -> [M+1, N]
    else:
        sp = pad_xy_zero(s)  # [M, N] -> [M+2, N+2]
        up = pad_xy_zero(u)  # [M-2, N-1] -> [M, N+1]
        vp = pad_xy_zero(v)  # [M-1, N-2] -> [M+1, N]

    # Useful for indexing the arrays later on
    west = np.s_[:-1]
    east = np.s_[1:]
    south = np.s_[1:]
    north = np.s_[:-1]
    inner = np.s_[1:-1]

    # Donor cell upwind scheme (2 directions seperately)
    us = np.where(up > 0, up * sp[inner, west], up * sp[inner, east])  # [M, N+1]
    vs = np.where(vp > 0, vp * sp[south, inner], vp * sp[north, inner])  # [M+1, N]

    # Combine advection from all surrounding cells into one
    adv_x = us[:, west] - us[:, east]  # [M, N]
    adv_y = vs[south, :] - vs[north, :]  # [M, N]

    return adv_x + adv_y  # [M, N]


def vertical_advection(fv, s_lower, s_upper):
    """Calculate 1d upwind advection of vertical flux.

    Upwind advection with fv positive downwards, so:

    fv * s = fv * s_upper if fv > 0
           = fv * s_lower otherwise
    """
    return np.where(fv >= 0, fv * s_upper, fv * s_lower)


def vertical_dispersion(fv, s_lower, s_upper, kvf):
    """Calculate additional vertical mixing due to convective dispersion.

    dispersion = kvf * |Fv| * dS/dz
    """
    return kvf * np.abs(fv) * (s_upper - s_lower)


def stabilize_fluxes(fx, fy, s, dt):
    """Limit the horizontal fluxes: at most half of the water in a cell moves per timestep.

    This is a safety margin. It leaves water for the vertical flux, that can empty the
    cell further, so that storages don't become negative.

    Arguments:
        fx, fy: fluxes in both layers [kg s-1]
        s: water in the cells of both layers [kg]
        dt: timestep [s]

    Returns:
        fx, fy: the limited fluxes. Missing values become 0, as if there is no wind
        factor: what the fluxes were multiplied with, 1 if there was no need to limit them
    """
    # TODO: make 1/2 configurable?
    limit = 1 / 2 * s
    factor = limit / np.maximum((np.abs(fx) + np.abs(fy)) * dt, limit)
    return np.nan_to_num(fx * factor), np.nan_to_num(fy * factor), factor


def divergence(fx, fy, periodic_x=False):
    if periodic_x:
        dfx = np.gradient(pad_x_wrap(fx), axis=-1)[:, 1:-1]
    else:
        dfx = np.gradient(fx, axis=-1)
    # Note: latitude decreasing, hence negative fy gradient is divergence
    return dfx - np.gradient(fy, axis=-2)


def diagnose_transport(before, after, precip, evap, area, dy, dx, dt, periodic_x=False):
    """Diagnose how much water moves during one interval of the input.

    This doesn't depend on what we track, on the direction, or on the timestep. It is an
    average over the interval, as rain and evaporation already are. So the balance can be
    checked by hand: the water at the end is the water at the start, plus what moved.

    Reanalysis data have the wind at the start and end of the interval, not the average.
    The mean of the two is an estimate. Interpolating in time would give the same total.

    Arguments:
        before, after: s [kg m-2], fx and fy [kg m-1 s-1] in both layers, at the start and
            end of the interval
        precip, evap: precipitation and evaporation during the interval [kg m-2 s-1]
        area: area of the grid cells [m2], in a shape that fits the other arrays
        dy, dx: size of the grid cells [m]
        dt: length of the interval [s]
        periodic_x: whether the grid is periodic in the x direction

    Returns:
        fx, fy: water that moves eastward and northward, in both layers [kg s-1]. Missing
            values become 0, as if there is no wind
        fz: water that moves from the upper to the lower layer [kg m-2 s-1]
    """
    fx = np.nan_to_num((before["fx"] + after["fx"]) / 2 * dy)
    fy = np.nan_to_num((before["fy"] + after["fy"]) / 2 * dx)
    fz = calculate_fz(
        fx, fy, precip, evap, before["s"], after["s"], area, dt, periodic_x
    )
    return fx, fy, fz


def calculate_fz(fx, fy, precip, evap, s0, s1, area, dt, periodic_x=False):
    """Calculate the vertical flux.

    The vertical flux is calculated as a closure term. Residuals are distributed
    proportionally to the amount of moisture in each layer.

    Arguments:
        fx, fy: horizontal fluxes in both layers [kg s-1]
        precip, evap: precipitation and evaporation [kg m-2 s-1]
        s0: states in both layers at the start of the interval [kg m-2]
        s1: states at the end of the interval (always forward looking)
        area: area of the grid cells [m2], in a shape that fits the other arrays
        dt: length of the interval [s]
        periodic_x: whether the grid is periodic in the x direction

    Returns:
        fz: vertical flux [kg m-2 s-1], positive downward

    Examples:

        In the absence of any horizontal fluxes and sources or sinks, this result can be
        verified manually. The lower layer grows from 6 to 7, the upper shrinks from 10
        to 8.

        >>> none = np.zeros((2, 3, 3))
        >>> s0 = np.stack([np.full((3, 3), 6), np.full((3, 3), 10)])
        >>> s1 = np.stack([np.full((3, 3), 7), np.full((3, 3), 8)])
        >>> calculate_fz(none, none, none[0], none[0], s0, s1, area=1, dt=1)
        array([[1.46666667, 1.46666667, 1.46666667],
               [1.46666667, 1.46666667, 1.46666667],
               [1.46666667, 1.46666667, 1.46666667]])

    """
    s_mean = (s1 + s0) / 2
    outflow = np.stack([divergence(u, v, periodic_x) for u, v in zip(fx, fy)]) / area
    rain = precip * s_mean / s_mean.sum(axis=0)

    # Evaluate all terms in the moisture balance except the unknown fz and the error
    residual = s1 - s0 + dt * (outflow + rain)
    residual[0] -= dt * evap

    # Choose the vertical flux such that the error that remains is proportional to the
    # moisture in each layer: error_lower / s_lower = error_upper / s_upper
    return (residual[0] - s1[0] / s1.sum(axis=0) * residual.sum(axis=0)) / dt


def limit_fz(fz, s0, s1, dt, kvf):
    """Limit the vertical flux: during a timestep, it can at most empty the smallest layer.

    That is the gross flux, with the mixing: kvf + 1 times the net flux fz [kg m-2 s-1].
    """
    # TODO why is this not 'just' the upstream bucket?
    limit = ((s0 + s1) / 2).min(axis=0) / (kvf + 1) / dt
    return np.clip(fz, -limit, limit)


def track_step(
    s_track, s_start, s_end, fx, fy, fz, enters, leaves, area, dt, kvf, periodic_x=False
):
    """Move the tracked moisture one timestep further, forward or backward in time.

    Backward tracking is the same as forward tracking with the time reversed: swap the
    states, change the sign of the fluxes, and let moisture enter as precipitation and
    leave as evaporation.

    Arguments:
        s_track: tracked moisture in both layers [kg m-2]
        s_start, s_end: all moisture, at the start and end of the step, in the direction
            of the tracking [kg m-2]
        fx, fy: horizontal fluxes in both layers [kg s-1]
        fz: vertical flux [kg m-2 s-1], positive downward
        enters: tagged moisture that enters each layer [kg m-2 s-1]
        leaves: all moisture that leaves each layer to the surface [kg m-2 s-1]
        area: area of the grid cells [m2], in a shape that fits the other arrays
        dt: timestep [s]
        kvf: net to gross vertical flux multiplication parameter
        periodic_x: whether the grid is periodic in the x direction

    Returns:
        s_track: tracked moisture at the end of the step
        found: tracked moisture that left each layer to the surface [kg m-2]
        losses: tracked moisture that is removed at the boundary, or because it exceeds
            all moisture that is there [kg m-2]
        gains: moisture added to prevent negative values [kg m-2]
    """
    fraction = np.minimum(s_track / s_start, 1.0)

    # TODO: apply terms in successive steps instead of all at once?
    advection = [
        horizontal_advection(
            c, stagger_x(u, periodic_x), stagger_y(v, periodic_x), periodic_x
        )
        for c, u, v in zip(fraction, fx, fy)
    ]
    downward = vertical_advection(fz, *fraction) + vertical_dispersion(
        fz, *fraction, kvf
    )
    exchange = np.stack([downward, -downward])
    found = dt * leaves * fraction

    # TODO: treat water that appears or vanishes without a cause (in ERA5, or because we
    # limit the wind) the same in both directions. Now it gets no tag if it appears in the
    # direction of the tracking, and leaves its tag behind if it vanishes. But what appears
    # forward in time, vanishes backward. So forward, water that appears gets no tag, while
    # backward, its tag stays, as if the water had been there all along.
    # See "Forward and backward don't agree" in docs/exploration.md
    s_track = s_track + dt * (np.stack(advection) / area + exchange + enters) - found

    # Remove boundary transport from s_track and bookkeep losses
    boundary = get_boundary(s_track[0], periodic=periodic_x)
    losses = np.where(boundary, s_track.sum(axis=0), 0)
    s_track = np.where(boundary, 0, s_track)

    # Move what doesn't fit in one layer to the other one, otherwise it would be lost
    overshoot = np.maximum(0, s_track - s_end)
    s_track = s_track - overshoot + overshoot[::-1]

    # Account for negative storages that are set to zero: "numerically gained water"
    gains = np.maximum(0, -s_track).sum(axis=0)
    s_track = np.maximum(s_track, 0)

    # At this point the storages could still be overfull. What doesn't fit is lost
    losses = losses + np.maximum(0, s_track - s_end).sum(axis=0)
    s_track = np.minimum(s_track, s_end)

    return s_track, found, losses, gains
