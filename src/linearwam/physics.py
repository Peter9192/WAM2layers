"""One time step of moisture tracking, as pure functions.

Two things are kept apart, because only the second one is linear:

- `prepare`: from the weather (moisture, winds, rain, evaporation) to the coefficients of
  a step: how much water crosses each cell face, how much is exchanged vertically, etc.
  All limiters and stability corrections are here. Tagged moisture plays no role.
- `step`: moves tagged moisture with these coefficients. This is a linear function,
  so it has a transpose. JAX can derive that: `transposed_step`.

Arrays have shape [layer, latitude, longitude]. Layer 0 is the upper, layer 1 the lower one.
Latitude decreases with the row number. All amounts are per time step, in kg/m2 (or in
kg for the transport through cell faces). The vertical flux is positive downward.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

UPPER, LOWER = 0, 1


class Physics(NamedTuple):
    """Choices in the scheme. The defaults give the exactly linear model."""

    kvf: float = 3.0  # extra vertical mixing, as a multiple of the net vertical flux
    # "donor": a cell never gives away more than it has. Same fluxes in both directions.
    # "main": the limits of WAM2layers, which depend on the direction of tracking.
    limiter: str = "donor"
    # Correct the horizontal fluxes, as little as possible, so that they agree with
    # the changes in moisture, rain and evaporation. See `closing_flux`.
    close_balance: bool = True
    # Water that disappears in the weather data for unknown reasons takes tagged water along.
    leak: bool = True
    # WAM2layers divides rain and evaporation by the cell area (m2) once too often.
    units_bug: bool = False
    # Cut off tagged moisture above the total, and below zero. Not linear.
    clip: bool = False
    periodic: bool = False


MAIN = Physics(limiter="main", close_balance=False, leak=False, units_bug=True, clip=True)


class Grid(NamedTuple):
    area: jax.Array  # [latitude, 1] in m2
    dx: jax.Array  # [latitude, 1] in m
    dy: jax.Array  # in m
    interior: jax.Array  # [latitude, longitude]; 0 along the edge of the domain, 1 inside


class Weather(NamedTuple):
    """The input of one time step (or with an extra time dimension: of many)."""

    s0: jax.Array  # moisture at the start of the step [layer, lat, lon], kg/m2
    s1: jax.Array  # moisture at the end of the step
    fx: jax.Array  # eastward flux halfway [layer, lat, lon], kg/m/s
    fy: jax.Array  # northward flux halfway
    precip: jax.Array  # [lat, lon], kg/m2/s
    evap: jax.Array


class Coefficients(NamedTuple):
    """Everything that `step` needs. Together these define a sparse matrix."""

    s: jax.Array  # moisture that the tagged moisture is part of [layer, lat, lon]
    fx: jax.Array  # through west/east faces, kg [layer, lat, lon + 1]
    fy: jax.Array  # through north/south faces, kg [layer, lat + 1, lon]
    fz: jax.Array  # net downward flux, kg/m2 [lat, lon]
    mixing: jax.Array  # extra exchange between the layers, kg/m2 [lat, lon]
    precip: jax.Array  # per layer, kg/m2 [layer, lat, lon]
    evap: jax.Array  # per layer (upper is always zero)
    leak: jax.Array  # water that disappears without explanation, per layer
    appear: jax.Array  # water that appears without explanation, per layer


def make_grid(latitude, longitude, periodic=False, dtype=None) -> Grid:
    """Cell sizes as in WAM2layers, in the precision of the coordinates or in `dtype`.

    In single precision the area has rounding errors up to 4e-5. The order of the
    calculations is the same as in WAM2layers, so that these errors are the same as well.
    """
    lat, lon = (np.asarray(x, dtype=dtype) for x in (latitude, longitude))
    metres_per_degree, earth_radius = 111089.56, 6.371e6
    ddx, ddy = np.abs(lon[1] - lon[0]), np.abs(lat[1] - lat[0])
    pi = np.pi
    lat_n, lat_s = np.minimum(90.0, lat + 0.5 * ddx), np.maximum(-90.0, lat - 0.5 * ddx)
    sines = abs(np.sin(lat_s * pi / 180.0) - np.sin(lat_n * pi / 180.0))
    area = pi / 180.0 * earth_radius**2 * ddx * sines
    dx_n = ddx * metres_per_degree * np.cos((lat + ddx / 2) * pi / 180)
    dx_s = ddx * metres_per_degree * np.cos((lat - ddx / 2) * pi / 180)
    dx = 0.5 * (dx_n + dx_s)
    interior = np.zeros((lat.size, lon.size), dtype=lat.dtype)
    interior[1:-1, slice(None) if periodic else slice(1, -1)] = 1
    dy = np.asarray(ddy * metres_per_degree, dtype=lat.dtype)
    return Grid(*map(jnp.asarray, (area[:, None], dx[:, None], dy, interior)))


def west_east(x, periodic):
    """Values at the west and the east side of each cell face: [..., longitude + 1]."""
    if periodic:
        return (
            jnp.concatenate([x[..., -1:], x], axis=-1),
            jnp.concatenate([x, x[..., :1]], axis=-1),
        )
    zero = jnp.zeros_like(x[..., :1])
    return jnp.concatenate([zero, x], -1), jnp.concatenate([x, zero], -1)


def north_south(x):
    """Values at the north and the south side of each cell face: [..., latitude + 1, :]."""
    zero = jnp.zeros_like(x[..., :1, :])
    return jnp.concatenate([zero, x], -2), jnp.concatenate([x, zero], -2)


def advect(r, fx, fy, periodic):
    """Net inflow (kg) when each face gets the concentration r of the cell upstream."""
    west, east = west_east(r, periodic)
    north, south = north_south(r)
    qx = jnp.where(fx > 0, fx * west, fx * east)
    qy = jnp.where(fy > 0, fy * south, fy * north)
    return qx[..., :-1] - qx[..., 1:] + qy[..., 1:, :] - qy[..., :-1, :]


def outflow(fx, fy):
    """Total outflow (kg) through the four faces of each cell."""
    pos, neg = lambda f: jnp.maximum(f, 0), lambda f: jnp.maximum(-f, 0)
    return (
        pos(fx[..., 1:]) + neg(fx[..., :-1]) + pos(fy[..., :-1, :]) + neg(fy[..., 1:, :])
    )


def ratio(x, y):
    """x / y, and 0 where y is 0. Safe for derivatives as well."""
    return jnp.where(y == 0, 0, x / jnp.where(y == 0, 1, y))


def solve_poisson(b, periodic):
    """Find x with (sum of the four neighbours of x) - 4 x = b, and x = 0 along the edge.

    Sines are the eigenvectors of this problem, so a Fourier transform solves it directly.
    """
    ny = b.shape[-2] - 2
    odd = lambda z: jnp.concatenate([z, 0 * z[:1], -z[::-1], 0 * z[:1]])
    inner = b[1:-1] if periodic else b[1:-1, 1:-1]
    extended = odd(inner)
    if not periodic:
        extended = odd(extended.T).T
    my, mx = extended.shape
    wave_y = 2 * jnp.cos(2 * jnp.pi * jnp.arange(my) / my) - 2
    wave_x = 2 * jnp.cos(2 * jnp.pi * jnp.arange(mx // 2 + 1) / mx) - 2
    eigenvalues = (wave_y[:, None] + wave_x).astype(b.dtype)
    x = jnp.fft.irfft2(ratio(jnp.fft.rfft2(extended), eigenvalues), s=(my, mx))
    x = x[:ny] if periodic else x[:ny, : inner.shape[1]]
    return jnp.pad(x, ((1, 1), (0, 0) if periodic else (1, 1)))


def closing_flux(missing, periodic):
    """The smallest fluxes (kg through each cell face) that bring `missing` kg to each cell.

    "Smallest" is the sum of squares over all faces. That solution is the gradient of a
    potential, which follows from a Poisson equation. The water comes from the edge.
    """
    potential = solve_poisson(missing, periodic)
    west, east = west_east(potential, periodic)
    north, south = north_south(potential)
    return west - east, south - north


def prepare(w: Weather, grid: Grid, dt, physics: Physics, backward=False) -> Coefficients:
    """From the weather to the coefficients of one step.

    With backward=True, tagged moisture is relative to the moisture at the end of the step,
    as in backward tracking of WAM2layers. The exact transpose doesn't need that.
    """
    s = w.s1 if backward else w.s0
    fx, fy = w.fx * grid.dy * dt, w.fy * grid.dx * dt  # through a whole cell face, kg
    precip, evap = w.precip * dt, w.evap * dt
    main = physics.limiter == "main"

    if main:  # water moves at most one cell per step, split over x and y
        total = jnp.abs(fx) + jnp.abs(fy)
        limit = 0.5 * s * grid.area
        fx = jnp.sign(fx) * jnp.minimum(abs(fx), ratio(abs(fx), total) * limit)
        fy = jnp.sign(fy) * jnp.minimum(abs(fy), ratio(abs(fy), total) * limit)

    # From cell centres to cell faces; nothing crosses the outer edge
    west, east = west_east(fx, physics.periodic)
    north, south = north_south(fy)
    fx, fy = 0.5 * (west + east), 0.5 * (north + south)
    if not physics.periodic:
        fx = fx.at[..., 0].set(0).at[..., -1].set(0)
    fy = fy.at[..., 0, :].set(0).at[..., -1, :].set(0)

    precip_layers = precip * s / s.sum(0)  # rain comes from both layers
    evap_layers = jnp.stack([jnp.zeros_like(evap), evap])

    if physics.close_balance:
        total = advect(jnp.ones_like(s), fx, fy, physics.periodic).sum(0)
        missing = (w.s1 - w.s0).sum(0) - evap + precip
        dfx, dfy = closing_flux(missing * grid.area - total, physics.periodic)
        share = s / s.sum(0)
        west, east = west_east(share, physics.periodic)
        north, south = north_south(share)
        fx, fy = fx + dfx * (west + east) / 2, fy + dfy * (north + south) / 2

    if not main:  # a cell gives away at most what it has, after the rain
        available = jnp.maximum(s - precip_layers, 0) * grid.area
        out = outflow(fx, fy)
        part = jnp.where(out > available, ratio(available, out), 1)
        west, east = west_east(part, physics.periodic)
        north, south = north_south(part)
        fx = fx * jnp.where(fx > 0, west, east)
        fy = fy * jnp.where(fy > 0, south, north)

    # The vertical flux closes the water balance: what remains unexplained is divided over
    # the layers in proportion to their moisture
    inflow = advect(jnp.ones_like(s), fx, fy, physics.periodic) / grid.area
    if main:
        s_mean = (w.s0 + w.s1) / 2
        source = evap_layers - precip * s_mean / s_mean.sum(0)
    else:
        source = evap_layers - precip_layers
    if physics.units_bug:
        source = source / grid.area
    missing = w.s1 - w.s0 - inflow - source
    fz = missing[LOWER] - w.s1[LOWER] / w.s1.sum(0) * missing.sum(0)

    if main:
        fz_max = s_mean.min(0) / (physics.kvf + 1)
        fz = jnp.sign(fz) * jnp.minimum(abs(fz), fz_max)
        mixing = physics.kvf * abs(fz)
        available = None
    else:
        available = jnp.maximum(s - precip_layers - outflow(fx, fy) / grid.area, 0)
        fz = jnp.clip(fz, -available[LOWER], available[UPPER])
        available = available - jnp.stack([jnp.maximum(fz, 0), jnp.maximum(-fz, 0)])

    # The remaining difference with the weather data
    change = inflow + evap_layers - precip_layers + jnp.stack([-fz, fz])
    unexplained = w.s1 - w.s0 - change
    # Don't let rounding errors decide between leaking and appearing: compiled code may
    # decide differently in two places, and then derivatives are wrong (seen on the CPU).
    noise = 20 * jnp.finfo(s.dtype).eps * s
    unexplained = jnp.where(abs(unexplained) < noise, 0, unexplained)
    leak = jnp.maximum(-unexplained, 0) if physics.leak else jnp.zeros_like(s)
    if not main:
        leak = jnp.minimum(leak, available)
        # Extra mixing may use what is left. This only limits the mixing, not the balance.
        mixing = jnp.minimum(physics.kvf * abs(fz), (available - leak).min(0))
    appear = unexplained + leak
    return Coefficients(s, fx, fy, fz, mixing, precip_layers, evap_layers, leak, appear)


def move(r, c: Coefficients, grid: Grid, periodic):
    """Change of tagged moisture by transport, for concentrations r."""
    down = jnp.where(c.fz >= 0, c.fz * r[UPPER], c.fz * r[LOWER])
    down = down + c.mixing * (r[UPPER] - r[LOWER])
    return advect(r, c.fx, c.fy, periodic) / grid.area + jnp.stack([-down, down])


def step(tagged, c: Coefficients, grid: Grid, periodic=False):
    """Move tagged moisture (kg/m2) one time step ahead. Linear in `tagged`.

    Returns the new tagged moisture, and the tagged moisture that rained out per layer.
    Evaporation is simply added to the result, so it isn't part of this function.
    """
    r = tagged / c.s
    rain = c.precip * r
    return tagged + move(r, c, grid, periodic) - rain - c.leak * r, rain


def transposed_step(value, region, c: Coefficients, grid: Grid, periodic=False):
    """The transpose of `step`: one time step back in time.

    value: which part of a kg of water, at this place at the end of the step, will still
        rain out in the region?
    region: 1 (or a fraction) in the region, 0 elsewhere. Times 0 or 1 for the period.

    Returns the same as `value`, for the start of the step.

    Tagged moisture is in kg/m2, but what counts is the number of kg. That is why the
    cell area is needed: without it, the result is wrong wherever grid cells differ in size.
    """
    region = jnp.broadcast_to(region, value.shape)
    transpose = jax.linear_transpose(lambda x: step(x, c, grid, periodic), value)
    return transpose((value * grid.area, region * grid.area))[0] / grid.area


def reverse(c: Coefficients) -> Coefficients:
    """Turn around all fluxes: the approach of WAM2layers for backward tracking.

    Water then disappears by evaporation instead of precipitation.
    """
    return c._replace(fx=-c.fx, fy=-c.fy, fz=-c.fz, precip=c.evap, evap=c.precip)


def clipped_step(tagged, source, c: Coefficients, s_end, grid: Grid, periodic=False):
    """A time step as in WAM2layers, forward or (with `reverse`) backward. Not linear.

    Returns the new tagged moisture, what rained out (evaporated), losses and gains.
    """
    r = jnp.minimum(tagged / c.s, 1)
    sink = c.precip * r
    new = tagged + move(r, c, grid, periodic) - sink + source

    losses = ((1 - grid.interior) * new).sum(0)
    new = grid.interior * new
    # Water that doesn't fit in a layer goes to the other layer
    excess = jnp.maximum(0, new - s_end)
    new = new - excess + excess[::-1]
    # Negative values are set to zero, and what still doesn't fit is lost
    gains = jnp.maximum(-new, 0).sum(0)
    new = jnp.maximum(new, 0)
    losses = losses + jnp.maximum(0, new - s_end).sum(0)
    return jnp.minimum(new, s_end), sink, losses, gains
