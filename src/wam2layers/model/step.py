"""One timestep of the tracking: limit the fluxes, find the vertical flux, move."""

import numpy as np

from wam2layers.model.grid import Grid, outflow, upwind
from wam2layers.model.solvers import SOLVERS
from wam2layers.model.state import State, StepForcing
from wam2layers.model.vertical import (
    calculate_fz,
    surface,
    vertical_advection,
    vertical_convergence,
    vertical_dispersion,
)


def limit_fluxes(fx, fy, s, area, dt):
    """Reduce the fluxes where a grid cell would lose more moisture than it holds.

    CFL: Water cannot move further than one grid cell per timestep. The simulation
    splits a timestep where needed, except near the poles, where the cells are so
    narrow that this would take too many steps. There, this limit takes over. All
    fluxes out of such a cell are reduced by the same factor.

    Arguments:
        fx: eastward flux through the sides of each cell in kg/s, see face_fluxes
        fy: northward flux through the sides of each cell in kg/s
        s: moisture in each grid cell in kg/m2
        area: area of the grid cells in m2
        dt: timestep in seconds

    Returns:
        fx, fy: the reduced fluxes
        factor: the factor by which the fluxes out of each cell are reduced; 1 is none
    """
    available = np.maximum(s, 0) * area
    needed = outflow(fx, fy) * dt
    factor = np.where(
        needed > available, available / np.where(needed > 0, needed, 1), 1
    )
    factor_x, factor_y = upwind(fx, fy, factor)
    return fx * factor_x, fy * factor_y, factor


def courant_number(forcing: StepForcing, grid: Grid, dt) -> np.ndarray:
    """Return the part of the moisture that leaves each grid cell in one timestep.

    The upwind scheme is only stable if this is at most 1. It is the sum of what leaves
    through each side, divided by what the cell holds at the start.

    Returns:
        the Courant number of each grid cell, [L, M, N]
    """
    s_start, sign = (forcing.s1, -1) if dt < 0 else (forcing.s0, 1)
    mass = s_start * grid.area
    leaving = outflow(sign * forcing.fx, sign * forcing.fy) * abs(dt)
    # An empty cell has nothing to move; limit_fluxes stops what would leave it
    return leaving / np.where(mass > 0, mass, np.inf)


def step(
    state: State, forcing: StepForcing, tagging, grid: Grid, dt, kvf, scheme="upwind"
) -> State:
    """Move the tracked moisture one timestep forward, or backward if dt < 0.

    Arguments:
        state: the tracked moisture at the start of the step
        forcing: the atmosphere during the step
        tagging: which part of the moisture is tagged in each grid cell, 0 to 1, [M, N]
        grid: the size of the grid cells
        dt: timestep in seconds, negative to track backward
        kvf: net to gross vertical flux multiplication parameter
        scheme: the name of one of the solvers, see model/solvers

    Returns:
        The state at the end of the step
    """
    backward, dt = dt < 0, abs(dt)
    s0, s1, fx, fy, precip, evap = forcing
    s_start, s_end = (s1, s0) if backward else (s0, s1)

    # The fluxes through the sides of the grid cells, in the direction of tracking
    sign = -1 if backward else 1
    fx, fy = sign * fx, sign * fy
    fx, fy, correction = limit_fluxes(fx, fy, s_start, grid.area, dt)

    # The vertical flux follows from the change in time, always looking forward
    fz = calculate_fz(sign * fx, sign * fy, s0, s1, precip, evap, grid.area, dt, kvf)

    # Rain comes from all layers, and all moisture evaporates into the bottom layer
    precip = precip * s_start / s_start.sum(axis=0)
    evap = surface(evap, s_start)

    # Backward in time, rain and evaporation trade places
    source, sink = (precip, evap) if backward else (evap, precip)

    source = tagging * source
    s_track, tracked, losses, gains = move(
        state.s_track,
        s_start,
        s_end,
        fx,
        fy,
        sign * fz,
        source,
        sink,
        grid,
        dt,
        kvf,
        scheme,
    )
    return State(
        s_track,
        state.tracked + tracked,
        state.tagged + source.sum(axis=0) * dt,
        state.losses + losses,
        state.gains + gains,
        np.minimum(state.correction, correction),
    )


def move(
    s_track, s_start, s_end, fx, fy, fz, source, sink, grid, dt, kvf, scheme="upwind"
):
    """Move the tracked moisture along with all fluxes, in the direction of tracking.

    The change in tracked moisture is the sum of horizontal transport, exchange
    between the layers, newly tagged moisture (source) and moisture that leaves the
    atmosphere (sink). Transport and sink are proportional to the fraction of the
    moisture that is tracked.

    The first dimension of most arguments is the layer, from the bottom up.

    Arguments:
        s_track: tracked moisture at the start of the step, [L, M, N]
        s_start: total moisture at the start of the step, [L, M, N]
        s_end: total moisture at the end of the step, [L, M, N]
        fx: eastward flux through the sides of each cell in kg/s, see face_fluxes
        fy: northward flux through the sides of each cell in kg/s
        fz: downward flux between the layers, [L-1, M, N]
        source: moisture added to the tracked moisture, per second, [L, M, N]
        sink: all moisture leaving the atmosphere, per second, [L, M, N]
        grid: the size of the grid cells
        dt: timestep in seconds
        kvf: net to gross vertical flux multiplication parameter
        scheme: the name of one of the solvers, see model/solvers

    Returns:
        s_track: tracked moisture at the end of the step, [L, M, N]
        tracked: tracked moisture that left the atmosphere, [L, M, N]
        losses: moisture that crossed the boundary or didn't fit in the column, [M, N]
        gains: moisture added to prevent negative values, [M, N]
    """
    # The tracked part of the moisture; an empty layer has nothing tracked
    fraction = np.minimum(s_track / np.where(s_start > 0, s_start, np.inf), 1.0)

    transport = SOLVERS[scheme](fraction, fx, fy, s_start * grid.area, dt)
    below, above = fraction[:-1], fraction[1:]
    down = vertical_advection(fz, below, above) + vertical_dispersion(
        fz, below, above, kvf
    )
    exchange = vertical_convergence(down)
    tracked = dt * sink * fraction
    s_track = s_track + dt * (transport / grid.area + exchange + source) - tracked

    # Moisture that reaches the boundary has left the domain
    losses = np.where(grid.boundary, s_track.sum(axis=0), 0)
    s_track = np.where(grid.boundary, 0, s_track)

    # There can't be more tracked moisture than total moisture. Move the excess to the
    # layers in the same column that have room, in proportion to their room, and
    # remove what doesn't fit.
    excess = np.maximum(s_track - s_end, 0)
    room = np.maximum(s_end - s_track, 0)
    total_excess, total_room = excess.sum(axis=0), room.sum(axis=0)
    moved = np.minimum(total_excess, total_room)
    filled = moved / np.where(total_room > 0, total_room, 1)
    s_track = s_track - excess + room * filled
    losses += total_excess - moved

    # Set negative values to zero
    gains = np.maximum(-s_track, 0).sum(axis=0)
    s_track = np.maximum(s_track, 0)

    return s_track, tracked, losses, gains
