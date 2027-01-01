"""B. How much extra exchange is there between the layers? The setting kvf, or `mixing` in Python.

uv run assumptions/b_mixing.py eifel            # or africa
uv run assumptions/b_mixing.py eifel 1.5        # with the input averaged to 1.5°
"""

import sys

from common import run

variants = {f"kvf {x}": {"mixing": x} for x in [0, 0.5, 1, 2, 3, 5, 10]}
# Both layers are mixed after each timestep, so the extra exchange makes no difference any more
variants["complete mixing"] = {"mixing": 0, "groups": [[[0]], [[0]]]}
experiment = "mixing"
if sys.argv[2:] == ["1.5"]:
    variants = {name: settings | {"coarsen": 6} for name, settings in variants.items()}
    experiment = "mixing at 1.5 degrees"
run(sys.argv[1], experiment, variants)
