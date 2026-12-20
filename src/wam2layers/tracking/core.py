from functools import partial
from typing import NamedTuple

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


def stabilize_fluxes(fx, fy, s, area, dt):
    """Reduce the fluxes where they would move too much water in a single timestep.

    CFL: Water cannot move further than one grid cell per timestep. The simulation
    splits a timestep where needed, except near the poles, where the cells are so
    narrow that this would take too many steps. There, this limit takes over.

    Arguments:
        fx: eastward flux in kg/s, at the center of the grid cells
        fy: northward flux in kg/s, at the center of the grid cells
        s: moisture in each grid cell in kg/m2
        area: area of the grid cells in m2
        dt: timestep in seconds

    Returns:
        fx, fy: the reduced fluxes
        factor: the factor by which they are reduced; 1 means no reduction
    """
    outflow = (np.abs(fx) + np.abs(fy)) * dt
    available = s * area
    factor = available / np.maximum(outflow, available)
    return fx * factor, fy * factor, factor


def divergence(fx, fy, periodic_x=False):
    if periodic_x:
        dfx = np.gradient(pad_x_wrap(fx), axis=-1)[:, 1:-1]
    else:
        dfx = np.gradient(fx, axis=-1)
    # Note: latitude decreasing, hence negative fy gradient is divergence
    return dfx - np.gradient(fy, axis=-2)


def calculate_fz(fx, fy, s0, s1, precip, evap, area, dt, kvf, periodic_x=False):
    """Calculate the vertical flux between the layers.

    The vertical flux is the closure term of the moisture balance: it explains the
    changes that do not follow from horizontal transport, rain and evaporation. What
    still remains is distributed proportionally to the moisture in each layer.

    The first dimension of the states and horizontal fluxes is the layer: lower, upper.

    Arguments:
        fx: eastward flux in kg/s at the center of the grid cells, [2, M, N]
        fy: northward flux in kg/s at the center of the grid cells, [2, M, N]
        s0: moisture in kg/m2 at the start, always looking forward in time, [2, M, N]
        s1: moisture in kg/m2 at the end, [2, M, N]
        precip: rain in kg/m2/s, [M, N]
        evap: evaporation in kg/m2/s, [M, N]
        area: area of the grid cells in m2, [M, 1]
        dt: timestep in seconds
        kvf: net to gross vertical flux multiplication parameter. With a value of 0,
            the net and gross fluxes are equal.
        periodic_x: whether the grid is periodic in the x direction

    Returns:
        fz: vertical flux in kg/m2/s, positive downward, [M, N]

    Examples:

        Without horizontal fluxes, rain and evaporation, the upper layer loses 2 and
        the lower layer gains 1. The total is 1 short, which is distributed over
        the layers (7/15 for the lower one), so 1 + 7/15 has moved down.

        >>> zeros, ones = np.zeros((3, 3)), np.ones((3, 3))
        >>> no_flux = np.array([zeros, zeros])
        >>> s0 = np.array([6 * ones, 10 * ones])
        >>> s1 = np.array([7 * ones, 8 * ones])
        >>> fz = calculate_fz(
        ...     no_flux, no_flux, s0, s1, zeros, zeros, area=1, dt=1, kvf=0
        ... )
        >>> print(fz.round(3))
        [[1.467 1.467 1.467]
         [1.467 1.467 1.467]
         [1.467 1.467 1.467]]

    """
    s_mean = (s0 + s1) / 2
    outflow = np.array([divergence(u, v, periodic_x) for u, v in zip(fx, fy)]) / area
    rain = precip * s_mean / s_mean.sum(axis=0)
    evaporation = np.array([evap, 0 * evap])

    # Evaluate all terms in the moisture balance except the unknown fz and the error
    residual = s1 - s0 + dt * (outflow + rain - evaporation)

    # Compute fz such that the error is proportional to the moisture in each layer
    fz = residual[0] - s1[0] / s1.sum(axis=0) * residual.sum(axis=0)

    # During a timestep the gross vertical flux can at most empty the smallest layer
    # TODO why is this not 'just' the upstream bucket?
    limit = s_mean.min(axis=0) / (kvf + 1)
    return np.clip(fz, -limit, limit) / dt


class State(NamedTuple):
    """The tracked moisture now, and what happened to it since the last output.

    The first dimension of the 3D fields is the layer: lower, then upper.
    """

    s_track: np.ndarray  # tracked moisture in the atmosphere, kg/m2, [2, M, N]
    tracked: np.ndarray  # tracked moisture that left the atmosphere, kg/m2, [2, M, N]
    tagged: np.ndarray  # newly tagged moisture, kg/m2, [M, N]
    losses: np.ndarray  # crossed the boundary or didn't fit in the column, [M, N]
    gains: np.ndarray  # added to prevent negative values, kg/m2, [M, N]
    correction: np.ndarray  # strongest reduction of the fluxes, 1 is none, [2, M, N]

    @classmethod
    def start(cls, s_track):
        """Start with this tracked moisture, and nothing else."""
        zeros = 0 * s_track
        return cls(s_track, zeros, zeros[0], zeros[0], zeros[0], zeros + 1)


class Forcing(NamedTuple):
    """The atmosphere during one timestep, from the preprocessed data.

    The states are always in the order of time, also when tracking backward. The other
    fields are at the middle of the timestep.
    """

    s0: np.ndarray  # total moisture at the earliest time, kg/m2, [2, M, N]
    s1: np.ndarray  # total moisture at the latest time, kg/m2, [2, M, N]
    fx: np.ndarray  # eastward moisture flux, kg/m/s, [2, M, N]
    fy: np.ndarray  # northward moisture flux, kg/m/s, [2, M, N]
    precip: np.ndarray  # rain, kg/m2/s, [M, N]
    evap: np.ndarray  # evaporation, kg/m2/s, [M, N]


class Grid(NamedTuple):
    """The size of the grid cells."""

    area: np.ndarray  # m2, [M, 1]
    dx: np.ndarray  # length of the north and south sides, m, [M, 1]
    dy: float  # length of the east and west sides, m
    periodic: bool  # whether the grid wraps around in the x direction


def courant_number(forcing: Forcing, grid: Grid, dt) -> np.ndarray:
    """Return the part of the moisture that leaves each grid cell in one timestep.

    The upwind scheme is only stable if this is at most 1. It is the sum of what leaves
    through each side, divided by what the cell holds at the start.

    Returns:
        the Courant number of the cells that are not on the boundary, [2, M-2, N-2],
        or [2, M-2, N] if the grid is periodic
    """
    fx = np.stack([stagger_x(f * grid.dy, grid.periodic) for f in forcing.fx])
    fy = np.stack([stagger_y(f * grid.dx, grid.periodic) for f in forcing.fy])
    if not grid.periodic:  # nothing flows through the outer sides of the boundary
        fx = np.pad(fx, ((0, 0), (0, 0), (1, 1)))
        fy = np.pad(fy, ((0, 0), (0, 0), (1, 1)))
    outflow = (
        np.maximum(fx[..., 1:], 0)  # east
        + np.maximum(-fx[..., :-1], 0)  # west
        + np.maximum(fy[:, :-1], 0)  # north
        + np.maximum(-fy[:, 1:], 0)  # south
    )
    s = np.minimum(forcing.s0, forcing.s1)[:, 1:-1]
    courant = outflow * abs(dt) / (s * grid.area[1:-1])
    return courant if grid.periodic else courant[..., 1:-1]


def step(state: State, forcing: Forcing, tagging, grid: Grid, dt, kvf) -> State:
    """Move the tracked moisture one timestep forward, or backward if dt < 0.

    Arguments:
        state: the tracked moisture at the start of the step
        forcing: the atmosphere during the step
        tagging: which part of the moisture is tagged in each grid cell, 0 to 1, [M, N]
        grid: the size of the grid cells
        dt: timestep in seconds, negative to track backward
        kvf: net to gross vertical flux multiplication parameter

    Returns:
        The state at the end of the step
    """
    backward, dt = dt < 0, abs(dt)
    s0, s1, fx, fy, precip, evap = forcing
    s_start, s_end = (s1, s0) if backward else (s0, s1)

    # Convert the fluxes to kg/s through the sides of a grid cell, and limit them
    fx, fy, correction = stabilize_fluxes(
        fx * grid.dy, fy * grid.dx, s_start, grid.area, dt
    )

    # The vertical flux follows from the change in time, always looking forward
    fz = calculate_fz(fx, fy, s0, s1, precip, evap, grid.area, dt, kvf, grid.periodic)
    fx = np.stack([stagger_x(f, grid.periodic) for f in fx])
    fy = np.stack([stagger_y(f, grid.periodic) for f in fy])

    # Rain comes from both layers, and all moisture evaporates into the lower layer
    precip = precip * s_start / s_start.sum(axis=0)
    evap = np.stack([evap, 0 * evap])

    # Backward in time, all fluxes change sign, and rain and evaporation trade places
    source, sink = (precip, evap) if backward else (evap, precip)
    if backward:
        fx, fy, fz = -fx, -fy, -fz

    source = tagging * source
    s_track, tracked, losses, gains = move(
        state.s_track, s_start, s_end, fx, fy, fz, source, sink, grid, dt, kvf
    )
    return State(
        s_track,
        state.tracked + tracked,
        state.tagged + source.sum(axis=0) * dt,
        state.losses + losses,
        state.gains + gains,
        np.minimum(state.correction, correction),
    )


def move(s_track, s_start, s_end, fx, fy, fz, source, sink, grid, dt, kvf):
    """Move the tracked moisture along with all fluxes, in the direction of tracking.

    The change in tracked moisture is the sum of horizontal transport, exchange
    between the layers, newly tagged moisture (source) and moisture that leaves the
    atmosphere (sink). Transport and sink are proportional to the fraction of the
    moisture that is tracked.

    The first dimension of most arguments is the layer: lower, then upper.

    Arguments:
        s_track: tracked moisture at the start of the step, [2, M, N]
        s_start: total moisture at the start of the step, [2, M, N]
        s_end: total moisture at the end of the step, [2, M, N]
        fx: eastward flux through the cell interfaces, see horizontal_advection
        fy: northward flux through the cell interfaces, see horizontal_advection
        fz: downward flux between the layers, [M, N]
        source: moisture added to the tracked moisture, per second, [2, M, N]
        sink: all moisture leaving the atmosphere, per second, [2, M, N]
        grid: the size of the grid cells
        dt: timestep in seconds
        kvf: net to gross vertical flux multiplication parameter

    Returns:
        s_track: tracked moisture at the end of the step, [2, M, N]
        tracked: tracked moisture that left the atmosphere, [2, M, N]
        losses: moisture that crossed the boundary or didn't fit in the column, [M, N]
        gains: moisture added to prevent negative values, [M, N]
    """
    fraction = np.minimum(s_track / s_start, 1.0)

    transport = np.stack(
        [horizontal_advection(*layer, grid.periodic) for layer in zip(fraction, fx, fy)]
    )
    down = vertical_advection(fz, *fraction) + vertical_dispersion(fz, *fraction, kvf)
    exchange = np.stack([down, -down])
    tracked = dt * sink * fraction
    s_track = s_track + dt * (transport / grid.area + exchange + source) - tracked

    # Moisture that reaches the boundary has left the domain
    boundary = get_boundary(fz, periodic=grid.periodic)
    losses = np.where(boundary, s_track.sum(axis=0), 0)
    s_track = np.where(boundary, 0, s_track)

    # There can't be more tracked moisture than total moisture. Move the excess to the
    # other layer.
    excess = np.maximum(s_track - s_end, 0)
    s_track = s_track - excess + excess[::-1]

    # Set negative values to zero
    gains = np.maximum(-s_track, 0).sum(axis=0)
    s_track = np.maximum(s_track, 0)

    # Remove what still doesn't fit
    losses += np.maximum(s_track - s_end, 0).sum(axis=0)
    s_track = np.minimum(s_track, s_end)

    return s_track, tracked, losses, gains
