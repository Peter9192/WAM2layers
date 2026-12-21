from typing import NamedTuple

import numpy as np

from wam2layers.utils.grid import get_boundary


class Grid(NamedTuple):
    """The size of the grid cells, and which sides are open. Use Grid.create."""

    area: np.ndarray  # m2, [M, 1]
    dx: np.ndarray  # length of the north and south sides, m, [M, 1]
    dy: float  # length of the east and west sides, m
    open_east: np.ndarray  # 1 if moisture can pass the east side of a cell, [M, N]
    open_south: np.ndarray  # 1 if moisture can pass the south side of a cell, [M, N]
    boundary: np.ndarray  # True for the cells at the edge of the domain, [M, N]

    @classmethod
    def create(cls, area, dx, dy, shape, periodic=False):
        """The east side of the last column is only open if the grid is periodic."""
        open_east, open_south = np.ones(shape), np.ones(shape)
        open_south[-1] = 0
        if not periodic:
            open_east[:, -1] = 0
        boundary = get_boundary(np.zeros(shape), periodic)
        return cls(area, dx, dy, open_east, open_south, boundary)


def face_fluxes(fx, fy, grid: Grid, at_sides=False):
    """Return the fluxes through the east and the south side of each grid cell, in kg/s.

    The flux through a side is the average of the two cells next to it. Nothing flows
    through the outer sides of the grid, except east-west if the grid is periodic.

    At the edge: each array has one face per cell, also where there is no neighbour.
    The east side of the last column and the south side of the last row are outer
    faces, and are set to 0. The west side of the first column and the north side of
    the first row are those same zeros, rolled around (see west_and_north). So of the
    M x N values, M x (N-1) east-west and (M-1) x N north-south faces are interior, as
    on any finite grid; on a periodic grid all M x N east-west faces are. Moisture
    still leaves the domain: what reaches the cells at the edge is removed and counted
    as losses (see move).

    Why the average: the preprocessed data only has the flux in each cell, integrated
    over a layer. Where a cell holds much less moisture than its neighbour, the average
    can take more out of it in one step than it holds. With two layers that hardly
    happens (Courant number at most 1.2 for Eiffel), but with ten layers, thin dry
    layers reached 770. Using the moisture of the upwind cell instead only helps in one
    direction of time: tracking backward, the other cell loses the moisture (863). See
    trailblaze/FINDINGS.md, third round.

    Preprocessing can also give the fluxes through the sides already (at_sides; see
    the setting face_fluxes). Then they only need to be multiplied by the length of
    the sides.

    Arguments:
        fx: eastward flux at the centre of the grid cells in kg/m/s, [..., M, N]
        fy: northward flux at the centre of the grid cells in kg/m/s, [..., M, N]
        grid: the size of the grid cells, and which sides are open
        at_sides: whether fx and fy are already at the east and the south side

    Returns:
        fx: eastward flux through the east side of each cell, [..., M, N]
        fy: northward flux through the south side of each cell, [..., M, N]
    """
    if at_sides:  # the south side is as long as the average of the two cells
        east, south = fx * grid.dy, fy * (grid.dx + np.roll(grid.dx, -1, axis=-2)) / 2
    else:
        fx, fy = fx * grid.dy, fy * grid.dx
        east = (fx + np.roll(fx, -1, axis=-1)) / 2
        south = (fy + np.roll(fy, -1, axis=-2)) / 2
    return east * grid.open_east, south * grid.open_south


def west_and_north(fx, fy):
    """Return the fluxes through the west and the north side of each grid cell."""
    return np.roll(fx, 1, axis=-1), np.roll(fy, 1, axis=-2)


def net_outflow(fx, fy):
    """Return the net outflow of each grid cell, from the fluxes through its sides."""
    west, north = west_and_north(fx, fy)
    return fx - west + north - fy


def outflow(fx, fy):
    """Return the total outflow of each grid cell, from the fluxes through its sides."""
    west, north = west_and_north(fx, fy)
    return (
        np.maximum(fx, 0)
        + np.maximum(-west, 0)
        + np.maximum(north, 0)
        + np.maximum(-fy, 0)
    )


def upwind(fx, fy, s):
    """Return the value of s in the cell that the flux through each side comes from."""
    east, south = np.roll(s, -1, axis=-1), np.roll(s, -1, axis=-2)
    return np.where(fx > 0, s, east), np.where(fy > 0, south, s)


def horizontal_advection(s, fx, fy) -> np.ndarray:
    """Return the net inflow of s into each grid cell, with the upwind scheme.

    Through each side flows the flux times s in the cell it comes from.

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
    sx, sy = upwind(fx, fy, s)
    return -net_outflow(fx * sx, fy * sy)


# How much of the Lax-Wendroff correction to use, from the ratio r of the upwind and
# the downwind difference. All are 0 at a peak or a dip (r <= 0), and 1 where s changes
# linearly (r = 1). Used by limited_advection.
LIMITERS = {
    "minmod": lambda r: np.clip(r, 0, 1),
    "van_leer": lambda r: (r + abs(r)) / (1 + abs(r)),
    "mc": lambda r: np.maximum(0, np.minimum(np.minimum(2 * r, (1 + r) / 2), 2)),
    "superbee": lambda r: np.maximum(
        0, np.maximum(np.minimum(2 * r, 1), np.minimum(r, 2))
    ),
}


def limited_correction(s, flux, mass, dt, axis, limiter):
    """Return what a second-order scheme adds to the upwind value at each face.

    Lax-Wendroff adds half the difference between the downwind and the upwind cell,
    times 1 - C, the part that doesn't leave the upwind cell in this step. That makes
    it second order, but it overshoots where s changes abruptly. A flux limiter
    compares this difference with the one upwind, and reduces the correction where they
    differ, down to 0 at a peak or a dip. So no new extremes appear (TVD).

    Arguments:
        s: the value in each cell, [..., M, N]
        flux: the flux through the face to the next cell along this axis, in kg/s,
            positive towards the next cell: east, or south
        mass: the moisture in each cell, in kg
        dt: timestep in seconds
        axis: -1 for the faces to the east, -2 for the faces to the south
        limiter: one of LIMITERS
    """
    next_, previous, after_next = (np.roll(s, k, axis) for k in (-1, 1, -2))
    forward = flux > 0
    upwind = np.where(forward, s, next_)
    downwind = np.where(forward, next_, s)
    further_upwind = np.where(forward, previous, after_next)
    courant = abs(flux) * dt / np.where(forward, mass, np.roll(mass, -1, axis))
    difference = downwind - upwind
    r = (upwind - further_upwind) / np.where(difference == 0, 1, difference)
    return 0.5 * np.maximum(1 - courant, 0) * LIMITERS[limiter](r) * difference


def limited_advection(s, fx, fy, mass, dt, limiter) -> np.ndarray:
    """Return the net inflow of s into each grid cell, with a flux limiter.

    Like upwind (see horizontal_advection), but the value of s at each side of a cell
    gets a limited second-order correction, see limited_correction.

    The correction works along one direction at a time. Applied at the same time in
    both directions, it misses the part of the transport that goes diagonally, through
    the corner of a cell: a round blob in a diagonal wind became stretched across the
    wind. So s moves east-west first, and then north-south from the result
    (dimensional splitting).

    Why this is not an option of horizontal_advection: with the correction set to 0,
    this is split upwind, which differs slightly from the unsplit upwind there. Kept
    apart, the default stays exactly as it was, and doesn't need mass and dt.

    Arguments:
        s: array of shape [..., M, N], with latitude decreasing along M
        fx: eastward flux through the east side of each cell, [..., M, N]
        fy: northward flux through the south side of each cell, [..., M, N]
        mass: the moisture in each cell in kg, [..., M, N]
        dt: timestep in seconds
        limiter: one of LIMITERS
    """
    # East-west: the tracked moisture, and all moisture, after this part of the step
    sx, _ = upwind(fx, fy, s)
    sx = sx + limited_correction(s, fx, mass, dt, -1, limiter)
    tracked = s * mass - dt * net_outflow(fx * sx, 0 * fy)
    mass_x = mass - dt * net_outflow(fx, 0 * fy)
    s_x = tracked / np.where(mass_x > 0, mass_x, 1)

    # North-south, from there
    _, sy = upwind(fx, fy, s_x)
    sy = sy + limited_correction(s_x, -fy, mass_x, dt, -2, limiter)
    tracked = tracked - dt * net_outflow(0 * fx, fy * sy)
    return (tracked - s * mass) / dt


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

    # During a timestep the gross vertical flux can at most empty the smaller of the
    # two layers next to it. A layer between two others can lose moisture through both
    # sides at once, so it offers each side half of what it holds; without that, thin
    # layers with more than two layers went negative (trailblaze/FINDINGS.md, round 4).
    # Not only the layer the net flux comes from: mixing (kvf) also takes from the
    # other one. See "The limit on the vertical flux" in docs/theory.md.
    layer = np.arange(len(s_mean))[:, np.newaxis, np.newaxis]
    sides = np.where((layer == 0) | (layer == len(s_mean) - 1), 1, 2)
    share = s_mean / sides
    limit = np.minimum(share[:-1], share[1:]) / (kvf + 1)
    return np.clip(fz, -limit, limit) / dt


class State(NamedTuple):
    """The tracked moisture now, and what happened to it since the last output.

    The first dimension of the 3D fields is the layer, from the bottom up.
    """

    s_track: np.ndarray  # tracked moisture in the atmosphere, kg/m2, [L, M, N]
    tracked: np.ndarray  # tracked moisture that left the atmosphere, kg/m2, [L, M, N]
    tagged: np.ndarray  # newly tagged moisture, kg/m2, [M, N]
    losses: np.ndarray  # crossed the boundary or didn't fit in the column, [M, N]
    gains: np.ndarray  # added to prevent negative values, kg/m2, [M, N]
    correction: np.ndarray  # strongest reduction of the fluxes, 1 is none, [L, M, N]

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

    s0: np.ndarray  # total moisture at the earliest time, kg/m2, [L, M, N]
    s1: np.ndarray  # total moisture at the latest time, kg/m2, [L, M, N]
    fx: np.ndarray  # eastward flux through the east side of each cell, kg/s, [L, M, N]
    fy: np.ndarray  # northward flux through the south side, kg/s, [L, M, N]
    precip: np.ndarray  # rain, kg/m2/s, [M, N]
    evap: np.ndarray  # evaporation, kg/m2/s, [M, N]


def courant_number(forcing: Forcing, grid: Grid, dt) -> np.ndarray:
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
    state: State, forcing: Forcing, tagging, grid: Grid, dt, kvf, scheme="upwind"
) -> State:
    """Move the tracked moisture one timestep forward, or backward if dt < 0.

    Arguments:
        state: the tracked moisture at the start of the step
        forcing: the atmosphere during the step
        tagging: which part of the moisture is tagged in each grid cell, 0 to 1, [M, N]
        grid: the size of the grid cells
        dt: timestep in seconds, negative to track backward
        kvf: net to gross vertical flux multiplication parameter
        scheme: "upwind" (horizontal_advection), "mpdata" (mpdata_advection) or one
            of LIMITERS (limited_advection)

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
        scheme: "upwind" (horizontal_advection), "mpdata" (mpdata_advection) or one
            of LIMITERS (limited_advection)

    Returns:
        s_track: tracked moisture at the end of the step, [L, M, N]
        tracked: tracked moisture that left the atmosphere, [L, M, N]
        losses: moisture that crossed the boundary or didn't fit in the column, [M, N]
        gains: moisture added to prevent negative values, [M, N]
    """
    # The tracked part of the moisture; an empty layer has nothing tracked
    fraction = np.minimum(s_track / np.where(s_start > 0, s_start, np.inf), 1.0)

    mass = s_start * grid.area
    if scheme == "upwind":
        transport = horizontal_advection(fraction, fx, fy)
    elif scheme == "mpdata":
        transport = mpdata_advection(fraction, fx, fy, mass, dt)
    else:
        transport = limited_advection(fraction, fx, fy, mass, dt, scheme)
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
