"""Moisture tracking as a linear map, in JAX."""

import os

# Let JAX take GPU memory as needed, instead of reserving most of it at the start.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

# Allow double precision. The precision that is used follows from the input arrays.
jax.config.update("jax_enable_x64", True)
