"""The upwind scheme: through each side flows the flux times s in the cell it comes from."""

import numpy as np

from wam2layers.model.grid import net_outflow


def horizontal_advection(s, fx, fy, mass=None, dt=None) -> np.ndarray:
    """Return the net inflow of s into each grid cell, with the upwind scheme.

    Through each side flows the flux times s in the cell it comes from. Upwind needs
    neither the mass nor the timestep; they are arguments so that all solvers can be
    called in the same way (see SOLVERS).

    Arguments:
        s: array of shape [..., M, N], with latitude decreasing along M
        fx: eastward flux through the east side of each cell, [..., M, N]
        fy: northward flux through the south side of each cell, [..., M, N]

    Examples:

        Half of s moves east and half moves north:

        >>> s = np.zeros((3, 3))
        >>> s[1, 1] = 1
        >>> fx, fy = np.zeros((3, 3)), np.zeros((3, 3))
        >>> fx[1, 1], fy[0, 1] = 0.5, 0.5
        >>> horizontal_advection(s, fx, fy) + 0  # + 0 turns -0 into 0
        array([[ 0. ,  0.5,  0. ],
               [ 0. , -1. ,  0.5],
               [ 0. ,  0. ,  0. ]])

        Backward, the fluxes change sign, and nothing moves:

        >>> horizontal_advection(s, -fx, -fy) + 0
        array([[0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.]])
    """
    sx, sy = upwind_values(fx, fy, s)
    return -net_outflow(fx * sx, fy * sy)


def upwind_values(fx, fy, s):
    """Return the value of s in the cell that the flux through each side comes from."""
    east, south = np.roll(s, -1, axis=-1), np.roll(s, -1, axis=-2)
    return np.where(fx > 0, s, east), np.where(fy > 0, south, s)
