"""Does the part of the rain from "unexplained water" depend on how often we have input?

    PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu ../_shared/heavy.sh \
        ../linear-jax/.venv/bin/python discussion/unexplained_water.py runs/eiffel/config.yaml

Uses the linear scheme of explorer linear-jax with an open balance, for hourly data and for the same
data but only every third or sixth hour. (Its 20.5% is for the forward scheme of `main`.)
"""

import sys

from linearwam import io, run
from linearwam.physics import Physics

print("input  evaporation  edge  in the air  unexplained")
for hours in (1, 3, 6):
    config = io.Config.from_yaml(sys.argv[1], input_frequency=f"{hours}h")
    result = run.run(config, physics=Physics(close_balance=False, leak=False), write=False)
    parts = {name: float(value[0]) for name, value in run.budget(result).items()}
    columns = (parts[name] for name in ("e_track", "inflow", "atmosphere", "appear"))
    print(f"{hours} h   ", "  ".join(f"{x:8.1%}" for x in columns), flush=True)
