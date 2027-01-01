"""How large is a difference that means nothing? The same run with other timesteps.

uv run assumptions/timestep.py eifel            # or africa
"""

import sys

from common import run

# In s. All have to fit in an hour
run(
    sys.argv[1],
    "timestep",
    {f"{x} s": {"timestep": x} for x in [900, 600, 450, 225, 120, 60, 30]},
)
