"""Time the step in plain JavaScript for Eiffel, and compare with the output of main.

python discussion/step_on_cpu.py <reference folder> <temporary folder>
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.control_room.case import Case

reference, folder = Path(sys.argv[1]), Path(sys.argv[2])
folder.mkdir(parents=True, exist_ok=True)
case = Case(reference / "config-eiffel.yaml")
(folder / "meta.json").write_text(json.dumps(case.meta()))
(folder / "region.bin").write_bytes(case.region.tobytes())
for i in range(len(case.times)):
    (folder / f"{i}.bin").write_bytes(case.time_slice(i))
for _ in range(3):
    subprocess.run(["node", Path(__file__).with_suffix(".mjs"), folder], check=True)

upper, lower, evap, rain = np.fromfile(folder / "result.bin", "f4").reshape(4, *case.shape)
days = [xr.open_dataset(p).isel(time=0) for p in sorted(reference.glob("output/back*.nc"))]
for name, mine, theirs in [
    ("s_track_upper", upper, days[0].s_track_upper_restart.values),
    ("s_track_lower", lower, days[0].s_track_lower_restart.values),
    ("e_track", evap, sum(d.e_track.values.astype("f8") for d in days)),
    ("tagged_precip", rain, sum(d.tagged_precip.values.astype("f8") for d in days)),
]:
    print(f"{name:14} max |diff| / max {np.abs(mine - theirs).max() / theirs.max():.1e}")
