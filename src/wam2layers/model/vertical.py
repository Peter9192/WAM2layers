"""The vertical flux between the layers, and the exchange of tracked moisture."""

import numpy as np

from wam2layers.model.grid import net_outflow


def surface(field, like):
    """Return a field of the surface, [M, N], as the bottom layer of an [L, M, N] array."""
    return np.concatenate([field[np.newaxis], 0 * like[1:]])


def vertical_convergence(fz):
    """Return the net inflow of each layer, from the downward fluxes between them.

    Nothing passes the surface and the top, so the L - 1 fluxes between the layers
    give the change of L layers.
    """
    return np.diff(np.pad(fz, [(1, 1)] + [(0, 0)] * (fz.ndim - 1)), axis=0)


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


def calculate_fz(fx, fy, s0, s1, precip, evap, area, dt, kvf):
    """Calculate the vertical flux between the layers.

    The vertical flux is the closure term of the moisture balance: it explains the
    changes that do not follow from horizontal transport, rain and evaporation. What
    still remains is distributed proportionally to the moisture in each layer.

    The first dimension of the states and horizontal fluxes is the layer, from the
    bottom up. The flux between two layers is what the layers below it gain, so it is
    the sum of their residuals.

    Arguments:
        fx: eastward flux through the east side of each cell in kg/s, [L, M, N]; see
            face_fluxes
        fy: northward flux through the south side of each cell in kg/s, [L, M, N]
        s0: moisture in kg/m2 at the start, always looking forward in time, [L, M, N]
        s1: moisture in kg/m2 at the end, [L, M, N]
        precip: rain in kg/m2/s, [M, N]
        evap: evaporation in kg/m2/s, [M, N]
        area: area of the grid cells in m2, [M, 1]
        dt: timestep in seconds
        kvf: net to gross vertical flux multiplication parameter. With a value of 0,
            the net and gross fluxes are equal.

    Returns:
        fz: vertical flux between the layers in kg/m2/s, positive downward, [L-1, M, N]

    Examples:

        Without horizontal fluxes, rain and evaporation, the upper layer loses 2 and
        the lower layer gains 1. The total is 1 short, which is distributed over
        the layers (7/15 for the lower one), so 1 + 7/15 has moved down.

        >>> zeros, ones = np.zeros((3, 3)), np.ones((3, 3))
        >>> no_flux = np.array([zeros, zeros])  # through the sides of the cells
        >>> s0 = np.array([6 * ones, 10 * ones])
        >>> s1 = np.array([7 * ones, 8 * ones])
        >>> fz = calculate_fz(
        ...     no_flux, no_flux, s0, s1, zeros, zeros, area=1, dt=1, kvf=0
        ... )
        >>> print(fz.round(3))
        [[[1.467 1.467 1.467]
          [1.467 1.467 1.467]
          [1.467 1.467 1.467]]]

    """
    s_mean = (s0 + s1) / 2
    rain = precip * s_mean / s_mean.sum(axis=0)
    evaporation = surface(evap, s0)

    # Evaluate all terms in the moisture balance except the unknown fz and the error
    residual = s1 - s0 + dt * (net_outflow(fx, fy) / area + rain - evaporation)

    # Compute fz such that the error is proportional to the moisture in each layer
    error = s1 / s1.sum(axis=0) * residual.sum(axis=0)
    fz = np.cumsum(residual - error, axis=0)[:-1]

    return cap_vertical_flux(fz, s_mean, kvf) / dt


def cap_vertical_flux(fz, s_mean, kvf):
    """Cap the vertical flux, in kg/m2 per step, at what the layers next to it hold.

    During a timestep the gross vertical flux can at most empty the smaller of the
    two layers next to it. A layer between two others can lose moisture through both
    sides at once, so it offers each side half of what it holds; without that, thin
    layers with more than two layers went negative (trailblaze/FINDINGS.md, round 4).
    Not only the layer the net flux comes from: mixing (kvf) also takes from the
    other one. See "The limit on the vertical flux" in docs/theory.md.
    """
    layer = np.arange(len(s_mean))[:, np.newaxis, np.newaxis]
    sides = np.where((layer == 0) | (layer == len(s_mean) - 1), 1, 2)
    share = s_mean / sides
    limit = np.minimum(share[:-1], share[1:]) / (kvf + 1)
    return np.clip(fz, -limit, limit)
