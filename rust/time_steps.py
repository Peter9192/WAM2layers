"""How much does the time step matter for Eiffel? For DISCUSSION.md.

    python rust/time_steps.py <a config with preprocessed data, for example of compare_eiffel.py>

"Elsewhere" is the part of the tracked evaporation that has to move to get the map of the
shortest step. It says nothing about errors that stay with a short step, like numerical diffusion.
"""

import re
import sys
import tempfile
import time
from pathlib import Path

import wam2layers_rs
import xarray as xr

STEPS = [60, 120, 240, 480, 600, 900, 1200]


def run(config, step, folder):
    text = Path(config).read_text()
    text = re.sub(r"^timestep: .*$", f"timestep: {step}", text, flags=re.M)
    text = re.sub(r"^output_folder: .*$", f"output_folder: {folder}/{step}", text, flags=re.M)
    path = Path(folder) / f"{step}.yaml"
    path.write_text(text)
    start = time.perf_counter()
    wam2layers_rs.track(str(path), verbose=False)
    seconds = time.perf_counter() - start
    data = [xr.open_dataset(file) for file in sorted((Path(folder) / str(step)).glob("*track*.nc"))]
    # Per m2 to total: cells get smaller towards the poles
    weight = xr.ufuncs.cos(xr.ufuncs.deg2rad(data[0].latitude))
    source = sum((d.e_track * weight).squeeze().astype(float) for d in data)
    rain = sum(float((d.tagged_precip * weight).sum()) for d in data)
    return source.values, rain, seconds


with tempfile.TemporaryDirectory() as folder:
    best = None
    for step in STEPS:
        source, rain, seconds = run(sys.argv[1], step, folder)
        pattern = source / source.sum()
        best = pattern if best is None else best
        elsewhere = abs(pattern - best).sum() / 2
        print(
            f"{step:5d} s: found {100 * source.sum() / rain:.1f}% of the rain, "
            f"{100 * elsewhere:.2f}% elsewhere, {seconds:.1f} s"
        )
