"""The vertical flux: the part of the transport that is not in the input.

It is calculated once and stored in the preprocessed files. The tracking only calculates it
for files of older versions, that don't have it yet.

Everything here works on plain numpy arrays, and returns new arrays without changing its
input. Arrays with all layers have shape [layer, latitude, longitude]; the lowest layer
comes first. There can be more times at once: [layer, time, latitude, longitude].
"""

import numpy as np


def divergence(fx, fy, area, dy, dx, periodic_x=False):
    """Return what leaves each grid cell, minus what enters it [kg m-2 s-1].

    It is missing at the edges, because the transport from the cells outside is unknown.
    If the grid goes around the world, the first and last column are neighbours.
    """
    # The total through the side of a grid cell, instead of per m
    fx, fy = fx * dy, fy * dx

    others = [(0, 0)] * (fx.ndim - 2)
    around_x, around_y = [*others, (0, 0), (1, 1)], [*others, (1, 1), (0, 0)]
    if periodic_x:
        fx = np.pad(fx, around_x, mode="wrap")
    else:
        fx = np.pad(fx, around_x, constant_values=np.nan)
    fy = np.pad(fy, around_y, constant_values=np.nan)
    # Latitude is decreasing, so the next row is to the south
    dfx = (fx[..., 2:] - fx[..., :-2]) / 2
    dfy = (fy[..., 2:, :] - fy[..., :-2, :]) / 2
    return (dfx - dfy) / area


def calculate_fz(fx, fy, precip, evap, s0, s1, area, dy, dx, dt, periodic_x=False):
    """Calculate the vertical flux during one interval of the input.

    The vertical flux is calculated as a closure term: the water at the end is the water
    at the start, plus what moved. Residuals are distributed proportionally to the amount
    of moisture in each layer.

    This doesn't depend on what we track, on the direction, or on the timestep. All fluxes
    are averages over the interval, as rain and evaporation already are. If the input has
    the wind at the start and end of the interval, the mean of the two is an estimate.

    Arguments:
        fx, fy: water that moves eastward and northward, in each layer [kg m-1 s-1]
        precip, evap: precipitation and evaporation [kg m-2 s-1]
        s0: states in each layer at the start of the interval [kg m-2]
        s1: states at the end of the interval (always forward looking)
        area: area of the grid cells [m2], in a shape that fits the other arrays
        dy, dx: size of the grid cells [m]
        dt: length of the interval [s]
        periodic_x: whether the first and last column are neighbours

    Returns:
        fz: vertical flux through each boundary between two layers [kg m-2 s-1], positive
            downward. It is missing at the edges, because it depends on the transport from
            all neighbouring cells
        error: water that appears (or vanishes, if negative) in all layers together
            without a cause in the input [kg m-2 s-1]. Also missing at the edges

    Examples:

        In the absence of any horizontal fluxes and sources or sinks, this result can be
        verified manually. The lower layer grows from 6 to 7, the upper shrinks from 10
        to 8.

        >>> none = np.zeros((2, 3, 3))
        >>> s0 = np.stack([np.full((3, 3), 6), np.full((3, 3), 10)])
        >>> s1 = np.stack([np.full((3, 3), 7), np.full((3, 3), 8)])
        >>> grid = {"area": 1, "dy": 1, "dx": 1}
        >>> fz, error = calculate_fz(none, none, none[0], none[0], s0, s1, **grid, dt=1)
        >>> fz
        array([[[       nan,        nan,        nan],
                [       nan, 1.46666667,        nan],
                [       nan,        nan,        nan]]])

        One layer grows by 1 and the other shrinks by 2, so 1 has vanished:

        >>> error[1, 1]
        np.float64(-1.0)

    """
    s_mean = (s1 + s0) / 2
    outflow = divergence(fx, fy, area, dy, dx, periodic_x)
    rain = precip * s_mean / s_mean.sum(axis=0)

    # Evaluate all terms in the moisture balance except the unknown fz and the error
    residual = s1 - s0 + dt * (outflow + rain)
    residual[0] -= dt * evap

    # Choose the vertical flux such that the error that remains is proportional to the
    # moisture in each layer. What is missing then in the layers below a boundary, comes down
    # through it. Nothing comes through the top of the atmosphere
    error = residual.sum(axis=0)
    fz = (residual - s1 / s1.sum(axis=0) * error).cumsum(axis=0)[:-1]
    return fz / dt, error / dt
