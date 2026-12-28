"""How much water moves during an interval of the input.

Everything here works on plain numpy arrays, and returns new arrays without changing its
input. Arrays with both layers have shape [layer, latitude, longitude]; the lower layer
comes first.
"""

import numpy as np


def divergence(fx, fy, periodic_x=False):
    if periodic_x:
        dfx = np.gradient(np.pad(fx, ((0, 0), (1, 1)), mode="wrap"), axis=-1)[:, 1:-1]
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
