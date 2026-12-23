"""One timestep of the tracking, and the safeguards it needs.

Three things are capped, each named after what it caps (the flux limiters of the
solvers are something else: they make the transport more accurate):

- cap_outflow: a grid cell gives away no more than it holds (horizontal fluxes);
- cap_vertical_flux: the exchange between layers takes no more than each side holds
  (in vertical.py);
- fit_in_column: there is no more tracked moisture than moisture.
"""

import numpy as np

from wam2layers.model.grid import Grid, outflow
from wam2layers.model.solvers import SOLVERS
from wam2layers.model.solvers.upwind import upwind_values
from wam2layers.model.state import State, StepForcing
from wam2layers.model.vertical import (
    calculate_fz,
    surface,
    vertical_advection,
    vertical_convergence,
    vertical_dispersion,
)


def step(
    state: State,
    forcing: StepForcing,
    tagging,
    grid: Grid,
    dt,
    kvf,
    scheme="upwind",
) -> State:
    """Move the tracked moisture one timestep forward, or backward if dt < 0.

    The change in tracked moisture is the sum of horizontal transport, exchange
    between the layers, newly tagged moisture (source) and moisture that leaves the
    atmosphere (sink). Transport and sink are proportional to the part of the moisture
    that is tracked. Backward in time, the fluxes change sign, and rain and
    evaporation trade places.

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

    # The fluxes in the direction of tracking, capped where a cell would run dry
    sign = -1 if backward else 1
    fx, fy, correction = cap_outflow(sign * fx, sign * fy, s_start, grid.area, dt)

    # The vertical flux follows from the change in time, always looking forward
    fz = sign * calculate_fz(
        sign * fx, sign * fy, s0, s1, precip, evap, grid.area, dt, kvf
    )

    # Rain comes from all layers, and all moisture evaporates into the bottom layer
    precip = precip * s_start / s_start.sum(axis=0)
    evap = surface(evap, s_start)
    source, sink = (precip, evap) if backward else (evap, precip)
    source = tagging * source

    # The tracked part of the moisture; an empty layer has nothing tracked
    fraction = np.minimum(state.s_track / np.where(s_start > 0, s_start, np.inf), 1.0)

    transport = SOLVERS[scheme](fraction, fx, fy, s_start * grid.area, dt) / grid.area
    below, above = fraction[:-1], fraction[1:]
    down = vertical_advection(fz, below, above)
    down = down + vertical_dispersion(fz, below, above, kvf)
    exchange = vertical_convergence(down)
    tracked = dt * sink * fraction
    s_track = state.s_track + dt * (transport + exchange + source) - tracked

    # Moisture that reaches the boundary has left the domain
    losses = np.where(grid.boundary, s_track.sum(axis=0), 0)
    s_track = np.where(grid.boundary, 0, s_track)

    s_track, lost = fit_in_column(s_track, s_end)

    # Set negative values to zero
    gains = np.maximum(-s_track, 0).sum(axis=0)
    s_track = np.maximum(s_track, 0)

    return State(
        s_track,
        state.tracked + tracked,
        state.tagged + source.sum(axis=0) * dt,
        state.losses + (losses + lost),
        state.gains + gains,
        np.minimum(state.correction, correction),
    )


def cap_outflow(fx, fy, s, area, dt):
    """Reduce the fluxes where a grid cell would lose more moisture than it holds.

    CFL: Water cannot move further than one grid cell per timestep. The simulation
    splits a timestep where needed, except near the poles, where the cells are so
    narrow that this would take too many steps. There, this cap takes over. All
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
    factor_x, factor_y = upwind_values(fx, fy, factor)
    return fx * factor_x, fy * factor_y, factor


def fit_in_column(s_track, s_total):
    """Move tracked moisture that doesn't fit in its layer to the others in the column.

    There can't be more tracked moisture than total moisture. The excess goes to the
    layers in the same column that have room, in proportion to their room; what
    doesn't fit anywhere is removed.

    Returns:
        the tracked moisture, and what was removed in each column, [M, N]
    """
    excess = np.maximum(s_track - s_total, 0)
    room = np.maximum(s_total - s_track, 0)
    total_excess, total_room = excess.sum(axis=0), room.sum(axis=0)
    moved = np.minimum(total_excess, total_room)
    filled = moved / np.where(total_room > 0, total_room, 1)
    return s_track - excess + room * filled, total_excess - moved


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
    # An empty cell has nothing to move; cap_outflow stops what would leave it
    return leaving / np.where(mass > 0, mass, np.inf)
