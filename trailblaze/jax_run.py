"""Run a whole simulation with core.step in JAX, on the CPU or the GPU.

uv run --with "jax[cuda12]" python trailblaze/jax_run.py <config> numpy|cpu|gpu <out>

core.py is run as it is, with jax.numpy in place of numpy. Only the boundary mask is
made with numpy, because it is the same in every step.
"""

import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from wam2layers.config import Config
from wam2layers.tracking import core, simulation
from wam2layers.utils import grid as grid_module
from wam2layers.utils.grid import get_boundary

config_file, backend, output = sys.argv[1:4]
config = Config.from_yaml(config_file)
config.output_folder = Path(output)
sim = simulation.Simulation(config)

if backend != "numpy":
    import jax

    jax.config.update("jax_enable_x64", True)  # same precision as numpy
    import jax.numpy as jnp

    device = jax.devices("cpu" if backend == "cpu" else "gpu")[0]
    jax.config.update("jax_default_device", device)
    namespace = {"__name__": "jax_core", "np": jnp}
    for module in [grid_module, core]:  # with jax.numpy instead of numpy
        source = Path(module.__file__).read_text().replace("import numpy as np\n", "")
        source = source.replace("from wam2layers.utils.grid import", "# ")
        exec(compile(source, module.__name__, "exec"), namespace)  # noqa: S102
    namespace["get_boundary"] = lambda field, periodic: get_boundary(
        np.zeros(field.shape), periodic
    )
    grid = sim.data.grid
    dt, kvf = sim.dt.total_seconds(), config.kvf

    @partial(jax.jit, static_argnames=["dt"])
    def jax_step(state, forcing, tagging, dt):
        return namespace["step"](state, forcing, tagging, grid, dt, kvf)

    sim.state = jax.device_put(sim.state, device)
    simulation.step = lambda state, forcing, tagging, grid, dt, kvf: jax_step(
        state, forcing, jnp.asarray(tagging, dtype=float), dt
    )

start = time.perf_counter()
sim.run()
jax_note = " (includes compiling)" if backend != "numpy" else ""
print(f"{backend}: {time.perf_counter() - start:.1f} s{jax_note}")
print(sim.profile.summary())
