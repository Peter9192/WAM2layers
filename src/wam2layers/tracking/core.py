"""The physics of moisture tracking, as functions of numpy arrays.

All arrays have shape (latitude, longitude), and latitude decreases. Fluxes are at the
centre of the grid cells. They are positive towards the east, the north, and downward.
"""

import numpy as np

from wam2layers.utils.grid import get_boundary


def horizontal_advection(s, fx, fy, periodic_x=False) -> np.ndarray:
    """Return how much of a tracer each cell gains, with a donor cell scheme.

    The flux through the face between two cells is the mean of the fluxes in these cells.
    It carries the concentration of the cell that it comes from.

    Nothing passes the faces between two cells that are both on the edge of the domain, and
    nothing leaves the domain: what ends up in the cells on the edge is removed later.

    Arguments:
        s: concentration of the tracer (tagged / total water)
        fx, fy: water transport per grid cell, in kg s-1
        periodic_x: whether the first and the last longitude are neighbours

    Returns:
        gain of tracer per grid cell, in kg s-1

    Example:

        >>> s = np.zeros((5, 5))
        >>> s[2, 2] = 1
        >>> f = np.full((5, 5), 0.5)
        >>> horizontal_advection(s, f, f)
        array([[ 0. ,  0. ,  0. ,  0. ,  0. ],
               [ 0. ,  0. ,  0.5,  0. ,  0. ],
               [ 0. ,  0. , -1. ,  0.5,  0. ],
               [ 0. ,  0. ,  0. ,  0. ,  0. ],
               [ 0. ,  0. ,  0. ,  0. ,  0. ]])
    """
    gain = np.zeros_like(s)

    # Faces between a cell and its neighbour to the east
    rows = slice(1, -1)
    west, east = np.s_[rows, :-1], np.s_[rows, 1:]
    flux = 0.5 * (fx[west] + fx[east])
    flux *= np.where(flux > 0, s[west], s[east])
    gain[west] -= flux
    gain[east] += flux
    if periodic_x:
        west, east = np.s_[rows, -1], np.s_[rows, 0]
        flux = 0.5 * (fx[west] + fx[east])
        flux *= np.where(flux > 0, s[west], s[east])
        gain[west] -= flux
        gain[east] += flux

    # Faces between a cell and its neighbour to the south
    columns = slice(None) if periodic_x else slice(1, -1)
    north, south = np.s_[:-1, columns], np.s_[1:, columns]
    flux = 0.5 * (fy[north] + fy[south])
    flux *= np.where(flux > 0, s[south], s[north])
    gain[south] -= flux
    gain[north] += flux
    return gain


def vertical_exchange(fz, s_lower, s_upper, kvf) -> np.ndarray:
    """Return how much tracer goes from the upper to the lower layer.

    The net flux carries the concentration of the layer that it comes from. On top of
    that, there is mixing in both directions, `kvf` times as strong as the net flux.
    """
    advection = fz * np.where(fz >= 0, s_upper, s_lower)
    mixing = kvf * np.abs(fz) * (s_upper - s_lower)
    return advection + mixing


def limit_horizontal_fluxes(fx, fy, mass, dt):
    """Reduce the fluxes where more water would leave a cell than there is.

    Arguments:
        fx, fy: water transport per grid cell, in kg s-1
        mass: water in each grid cell, in kg
        dt: time step in s

    Returns:
        the fluxes, and the factor by which they were multiplied
    """
    outflow = (np.abs(fx) + np.abs(fy)) * dt
    limit = 0.5 * mass
    # No division where there is no flux: that would give NaN
    factor = np.divide(limit, outflow, out=np.ones_like(fx), where=outflow > limit)
    return fx * factor, fy * factor, factor


def divergence(fx, fy, periodic_x=False) -> np.ndarray:
    # Latitude decreases, hence the minus sign
    dfx = np.gradient(fx, axis=1)
    if periodic_x:
        dfx[:, 0] = 0.5 * (fx[:, 1] - fx[:, -1])
        dfx[:, -1] = 0.5 * (fx[:, 0] - fx[:, -2])
    return dfx - np.gradient(fy, axis=0)


def vertical_flux(s0, s1, transport, precip, evap, area, dt, kvf, periodic_x=False):
    """Return the vertical flux that closes the water balance, positive downward.

    What we can't explain is divided over the layers, in proportion to their water content.

    Arguments:
        s0, s1: water content (lower, upper) before and after the step, in kg m-2, where
            before and after are always on the calendar, also when tracking backward
        transport: ((fx, fy) of the lower layer, (fx, fy) of the upper layer), in kg s-1
        precip, evap: in kg m-2 s-1
        area: of the grid cells, in m2

    Returns:
        flux in kg m-2 s-1
    """
    mean_lower, mean_upper = (0.5 * (before + after) for before, after in zip(s0, s1))
    mean_total = mean_lower + mean_upper

    # NOTE: precipitation and evaporation are per m2 already, so dividing them by the area
    # is wrong: it makes them vanish from the balance. `main` does this, and the reference
    # results depend on it, so it stays until somebody decides about it (see REPORT.md).
    precip_lower = precip * mean_lower / mean_total
    precip_upper = precip * mean_upper / mean_total
    residual_lower = (s1[0] - s0[0]) + dt / area * (
        divergence(*transport[0], periodic_x) + precip_lower - evap
    )
    residual_upper = (s1[1] - s0[1]) + dt / area * (
        divergence(*transport[1], periodic_x) + precip_upper
    )
    share_lower = s1[0] / (s1[0] + s1[1])
    fz = residual_lower - share_lower * (residual_lower + residual_upper)

    # Mixing makes the total exchange (kvf + 1) times as large as the net flux, and it
    # should not empty a layer in one step
    limit = np.minimum(mean_lower, mean_upper) / (kvf + 1)
    return np.clip(fz, -limit, limit) / dt


def keep_within_bounds(tracked_lower, tracked_upper, s_lower, s_upper, periodic_x):
    """Remove tagged water from the edge, and never have more tagged water than water.

    Returns:
        tracked_lower, tracked_upper, losses, gains
    """
    edge = get_boundary(s_lower, periodic_x)
    losses = np.where(edge, tracked_lower + tracked_upper, 0)
    lower = np.where(edge, 0, tracked_lower)
    upper = np.where(edge, 0, tracked_upper)

    # What doesn't fit in one layer goes to the other
    excess_lower = np.maximum(lower - s_lower, 0)
    excess_upper = np.maximum(upper - s_upper, 0)
    lower += excess_upper - excess_lower
    upper += excess_lower - excess_upper

    # Negative amounts are set to zero: that adds water
    gains = np.maximum(-lower, 0) + np.maximum(-upper, 0)
    lower = np.maximum(lower, 0)
    upper = np.maximum(upper, 0)

    # What still doesn't fit is lost
    losses += np.maximum(lower - s_lower, 0) + np.maximum(upper - s_upper, 0)
    return np.minimum(lower, s_lower), np.minimum(upper, s_upper), losses, gains
