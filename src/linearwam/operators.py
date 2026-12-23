"""Questions that need the linear map itself: matrices, steady states and repeated cycles."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import scipy.sparse as sp

from linearwam import track
from linearwam.physics import LOWER, UPPER, Physics, prepare


def stencil(c, grid, periodic=False):
    """The matrix of one time step, for concentrations r, as eight 'diagonals'.

    Entry [k, layer, lat, lon] says how much (kg) this cell gets per unit of concentration
    in the west, east, north, south and other-layer neighbour, and in the cell itself
    (transport and mixing; rain; unexplained losses).
    """
    pos, neg = lambda f: jnp.maximum(f, 0), lambda f: jnp.maximum(-f, 0)
    west, east = pos(c.fx[..., :-1]), neg(c.fx[..., 1:])
    north, south = neg(c.fy[..., :-1, :]), pos(c.fy[..., 1:, :])
    out = neg(c.fx[..., :-1]) + pos(c.fx[..., 1:]) + pos(c.fy[..., :-1, :]) + neg(c.fy[..., 1:, :])
    down, up = (pos(c.fz) + c.mixing) * grid.area, (neg(c.fz) + c.mixing) * grid.area
    other = jnp.stack([up, down])
    self = -out - other[::-1]
    return jnp.stack([west, east, north, south, other, self, -c.precip * grid.area, -c.leak * grid.area])


def to_sparse(diagonals, interior, periodic=False):
    """A sparse matrix (scipy) from the output of `stencil`, for the cells inside the domain."""
    d = np.asarray(diagonals, dtype="float64")
    _, nz, ny, nx = d.shape
    number = np.arange(nz * ny * nx).reshape(nz, ny, nx)
    neighbours = [np.roll(number, 1, 2), np.roll(number, -1, 2), np.roll(number, 1, 1),
                  np.roll(number, -1, 1), number[::-1], number]
    values = [*d[:5], d[5:].sum(0)]
    rows, columns = np.tile(number.ravel(), 6), np.concatenate([n.ravel() for n in neighbours])
    matrix = sp.coo_array((np.concatenate([v.ravel() for v in values]), (rows, columns))).tocsr()
    inside = np.flatnonzero(np.broadcast_to(np.asarray(interior) > 0, (nz, ny, nx)))
    return matrix[inside][:, inside], inside


@jax.jit
def mean_stencil(data, steps, grid, dt):
    """Average matrix, evaporation and rain (kg per step) over all time steps."""
    def add(total, now):
        c = prepare(track.weather_at(data, now), grid, dt, Physics())
        new = stencil(c, grid), c.evap * grid.area, c.precip * grid.area
        return jax.tree.map(jnp.add, total, new), None

    shape = data.s0.shape[1:]
    zero = jnp.zeros((8, *shape), data.s0.dtype), jnp.zeros(shape, data.s0.dtype), jnp.zeros(shape, data.s0.dtype)
    total, _ = jax.lax.scan(add, zero, steps)
    return jax.tree.map(lambda x: x / len(steps.start), total)


def solve_steady_state(matrix, right_hand_side, transpose=False, solver="scipy"):
    """Solve matrix @ x + right_hand_side = 0, or the same with the transposed matrix."""
    if transpose:
        matrix = matrix.T
    if solver == "scipy":
        return sp.linalg.splu(matrix.tocsc()).solve(-right_hand_side)
    import splineax
    from jax.experimental.sparse import BCOO

    solver = {"klu": splineax.KLU, "spsolve": splineax.Spsolve}[solver]()
    with jax.default_device(jax.devices("cpu")[0]):  # KLU doesn't exist for the GPU
        coo = matrix.tocoo()
        indices = jnp.stack([jnp.asarray(coo.row), jnp.asarray(coo.col)], axis=1)
        entries = BCOO((jnp.asarray(coo.data), indices), shape=matrix.shape)
        operator = splineax.BCOOLinearOperator(entries.sort_indices())
        return np.asarray(lx.linear_solve(operator, -jnp.asarray(right_hand_side), solver).value)


def repeating_cycle(regions, data, steps, grid, dt, physics=Physics(), tolerance=1e-5):
    """Backward tracking as if this period repeats forever, without spin-up.

    The value v at the start of the period should equal the value at its end. One period
    maps v to P v + q, so (I - P) v = q. GMRES only needs P v: one run of the model.
    Returns v, the result of the period with v as initial value, and the number of runs.
    """
    no_rain = steps._replace(tagging=jnp.zeros_like(steps.tagging))
    q, _ = track.adjoint(jnp.zeros((*regions.shape[:1], *data.s0.shape[1:]), data.s0.dtype),
                         regions, data, steps, grid, dt, physics)

    def residual(v):
        return v - track.adjoint(v, regions, data, no_rain, grid, dt, physics)[0]

    operator = lx.FunctionLinearOperator(residual, jax.eval_shape(lambda: q))
    solver = lx.GMRES(rtol=tolerance, atol=tolerance * 1e-3, restart=10)
    solution = lx.linear_solve(operator, q, solver, options={"y0": q})
    v, out = track.adjoint(solution.value, regions, data, steps, grid, dt, physics)
    change = float(jnp.abs(v - solution.value).max() / jnp.abs(v).max())
    return v, out, {"iterations": int(solution.stats["num_steps"]), "change in one more cycle": change}


def boxes(latitude, longitude, size):
    """Divide the domain into boxes of `size` by `size` cells: [box, lat, lon] with 0 and 1."""
    rows, columns = np.arange(latitude.size) // size, np.arange(longitude.size) // size
    number = rows[:, None] * (columns.max() + 1) + columns
    return (number[None] == np.arange(number.max() + 1)[:, None, None]).astype("float32")


def cascade(transfer, evaporated_part):
    """Which part of the evaporation in j finally rains out in i, if rain may evaporate again?

    transfer[i, j]: part of the evaporation in j that rains out in i, directly.
    evaporated_part[i]: part of the rain in i that evaporates again.

    With K = transfer, D = evaporated_part: K + K D K + K D K D K + ... = (I - K D)^-1 K.
    """
    return np.linalg.solve(np.eye(len(transfer)) - transfer * evaporated_part, transfer)
