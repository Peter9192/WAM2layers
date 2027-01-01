"""A. Where should the boundary between the layers be?

uv run assumptions/a_boundary.py eifel          # or africa: a few minutes, 1 GB of memory
"""

import sys

from common import run

case = sys.argv[1]
variants = {
    f"{factor:.2f} ps": {"boundaries": (factor,)}
    for factor in [0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
}
variants |= {
    "usual formula": {},
    "level 111": {"boundaries": (111,)},
    "half of the water": {"boundaries": ("half",)},
}
part = sys.argv[2:]  # e.g. 0 2: the first of two parts, to run them next to each other
if part:
    names = list(variants)[int(part[0]) :: int(part[1])]
    variants = {name: variants[name] for name in names}
run(case, "boundary", variants)
