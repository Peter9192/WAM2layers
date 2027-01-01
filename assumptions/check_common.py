"""Does the time loop of common.py give the same as the package? Run this before the experiments.

uv run assumptions/check_common.py
"""

from common import CASES, elsewhere, read_found, run

from wam2layers.datasets import era5
from wam2layers.io import load_region
from wam2layers.tracking import create_tags, get_budget, track
from wam2layers.utils.grid import get_cell_sizes

case = CASES["eifel"]
run("eifel", "check", {"two layers, 480 s": {"timestep": 480}})
found = read_found("eifel", "check", "two layers, 480 s")

wam_input = era5.preprocess(*case["period"], None, case["folder"])
tags = create_tags(load_region(case["region"], wam_input), wam_input, *case["tagging"])
output = track(wam_input, rain=tags, timestep=480)
print("the package:", get_budget(output))

expected = output.found.sum("layer") * get_cell_sizes(output)[0]
print(
    f"largest difference: {abs(found.values - expected.values).max() / expected.values.max():.1e}"
)
assert elsewhere(found.values, expected.values) < 0.01
