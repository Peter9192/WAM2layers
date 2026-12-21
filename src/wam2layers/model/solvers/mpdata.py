"""MPDATA: upwind, then a second upwind step with an antidiffusive flux."""

import numpy as np


def antidiffusive_flux(s, flux, mass, dt, axis):
    """Return the flux that undoes the numerical diffusion of an upwind step, in kg/s.

    Upwind behaves as if there were diffusion with a flux of |F| (1 - C) / 2 times the
    difference of s between two cells, with F the face flux in kg/s and C = |F| dt / m
    its Courant number (see the page on numerical diffusion). MPDATA undoes this with
    a second upwind step, so it has to write it as a flux times s. For the tracked
    fraction s, carried by a mass m that the flux F also moves, this is

        F_anti = |F| (1 - C) (s_next - s) / (s_next + s),

    where the difference over the sum stands for (ds/dx) / s, times the cell size, as
    in Smolarkiewicz (1984). The mass m is that of the two cells together, averaged,
    because the error belongs to the face, not to one of the cells. The mass itself
    needs no correction: it moves with F exactly.

    F_anti is at most |F| (1 - C), so its own Courant number is at most C (1 - C) <=
    1/4: the second step can't make s negative. Where s and s_next are both 0, nothing
    is corrected.

    Arguments:
        s: the value in each cell after the upwind step, [..., M, N]
        flux: the flux through the face to the next cell along this axis, in kg/s,
            positive towards the next cell: east, or south
        mass: the moisture in each cell at the start of the step, in kg
        dt: timestep in seconds
        axis: -1 for the faces to the east, -2 for the faces to the south
    """
    next_ = np.roll(s, -1, axis)
    face_mass = (mass + np.roll(mass, -1, axis)) / 2
    courant = abs(flux) * dt / np.where(face_mass > 0, face_mass, 1)
    total = s + next_
    ratio = (next_ - s) / np.where(total > 0, total, 1)
    return abs(flux) * np.maximum(1 - courant, 0) * ratio


def mpdata_along(s, flux, mass, dt, axis, corrective=True, nonoscillatory=True):
    """Move s along one axis with MPDATA; return the tracked moisture and all moisture.

    First an upwind step, then a second upwind step of the result with the
    antidiffusive flux (see antidiffusive_flux). The flux is positive towards the next
    cell along the axis, as in limited_correction.

    The non-oscillatory option (Smolarkiewicz and Grabowski, 1990) scales the
    antidiffusive flux down where it would bring s in a cell above the highest, or
    below the lowest, value of that cell and its neighbours, before and after the
    upwind step. This is flux-corrected transport: the upwind result is free of new
    extremes, and the correction only gets what fits within those bounds.
    """

    def inflow(face_flux):  # what comes in from the previous cell, minus what leaves
        return np.roll(face_flux, 1, axis) - face_flux

    def upwind_value(face_flux, s):
        return np.where(face_flux > 0, s, np.roll(s, -1, axis))

    tracked = s * mass + dt * inflow(flux * upwind_value(flux, s))
    new_mass = mass + dt * inflow(flux)
    s_up = tracked / np.where(new_mass > 0, new_mass, 1)
    if not corrective:
        return tracked, new_mass

    anti = antidiffusive_flux(s_up, flux, mass, dt, axis)
    anti = anti * upwind_value(anti, s_up)  # now the flux of tracked moisture
    if nonoscillatory:
        both = [np.roll(field, k, axis) for field in (s, s_up) for k in (-1, 0, 1)]
        room_up = (np.maximum.reduce(both) - s_up) * new_mass
        room_down = (s_up - np.minimum.reduce(both)) * new_mass
        incoming = np.maximum(np.roll(anti, 1, axis), 0) + np.maximum(-anti, 0)
        outgoing = np.maximum(anti, 0) + np.maximum(-np.roll(anti, 1, axis), 0)
        up = np.minimum(1, room_up / np.where(incoming > 0, dt * incoming, 1))
        down = np.minimum(1, room_down / np.where(outgoing > 0, dt * outgoing, 1))
        next_up, next_down = np.roll(up, -1, axis), np.roll(down, -1, axis)
        anti = anti * np.where(
            anti > 0, np.minimum(down, next_up), np.minimum(up, next_down)
        )
    tracked = tracked + dt * inflow(anti)
    return tracked, new_mass


def mpdata_advection(s, fx, fy, mass, dt, corrective=True, nonoscillatory=True):
    """Return the net inflow of s into each grid cell, with MPDATA.

    MPDATA (Smolarkiewicz, 1984) repeats the upwind step with an antidiffusive flux
    that undoes most of the numerical diffusion of the first step. Each step is upwind,
    so s stays positive and mass is conserved. Where s is smooth it is second order,
    like Lax-Wendroff. On its own, it can overshoot near sharp edges (a few percent);
    the non-oscillatory option prevents that, see mpdata_along.

    Like limited_advection, s moves east-west first, and then north-south from the
    result. This also takes care of the transport through the corners of the cells,
    for which the unsplit 2D MPDATA needs extra cross terms.

    Arguments:
        s: array of shape [..., M, N], with latitude decreasing along M
        fx: eastward flux through the east side of each cell, [..., M, N]
        fy: northward flux through the south side of each cell, [..., M, N]
        mass: the moisture in each cell in kg, [..., M, N]
        dt: timestep in seconds
        corrective: whether to do the corrective step; without it, this is split upwind
        nonoscillatory: whether to limit the correction, so that no new extremes appear
    """
    options = dict(corrective=corrective, nonoscillatory=nonoscillatory)
    tracked, mass_x = mpdata_along(s, fx, mass, dt, -1, **options)
    s_x = tracked / np.where(mass_x > 0, mass_x, 1)
    tracked, _ = mpdata_along(s_x, -fy, mass_x, dt, -2, **options)
    return (tracked - s * mass) / dt
