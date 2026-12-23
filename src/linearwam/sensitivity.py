"""Derivatives of a result to all input data and to the mixing parameter, in one run.

This part isn't linear: winds and moisture determine the coefficients of the model.
"""

from functools import partial

import jax
import jax.numpy as jnp

from linearwam import track
from linearwam.physics import Physics


def share(data, kvf, region, source, steps, grid, dt, per_block, physics=Physics()):
    """The part of the tagged rain that comes from evaporation in `source` (a weight 0-1)."""
    physics = physics._replace(kvf=kvf)

    # Reverse-mode derivatives need all intermediate states. Saving these per block of
    # time steps, and recomputing the ones in between, keeps the memory use low.
    @jax.checkpoint
    def block(value, steps):
        @jax.checkpoint
        def one_step(value, now):
            now = jax.tree.map(lambda x: x[None], now)
            value, out = track.adjoint.__wrapped__(value, region[None], data, now, grid, dt, physics)
            e = (out["e_track"][0] * source * grid.area).sum()
            return value, (e, (out["tagged_precip"][0] * grid.area).sum())

        return jax.lax.scan(one_step, value, steps, reverse=True)

    blocks = jax.tree.map(lambda x: x.reshape(-1, per_block), steps)
    value = jnp.zeros((1, *data.s0.shape[1:]), data.s0.dtype)
    _, (e, p) = jax.lax.scan(block, value, blocks, reverse=True)
    return e.sum() / p.sum()


@partial(jax.jit, static_argnames=("per_block", "physics"))
def share_and_gradient(data, kvf, region, source, steps, grid, dt, per_block, physics=Physics()):
    """Returns the share, and its derivatives to `data` (all fields and hours) and kvf."""
    return jax.value_and_grad(share, argnums=(0, 1))(
        data, kvf, region, source, steps, grid, dt, per_block, physics)
