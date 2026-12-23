"""Compare tracked evaporation of several layer setups for the Eiffel example.

compare.py <reference two-layer output> <run folders...>
"elsewhere" = half the summed absolute difference of the normalised patterns.
"""

import re
import sys
from pathlib import Path

import xarray as xr


def total(folder):
    files = sorted(Path(folder).glob("backtrack_*.nc"))
    ds = xr.open_mfdataset(files, combine="nested", concat_dim="time")
    return ds.e_track.sum("time").compute()


def elsewhere(a, b):
    return 0.5 * float(abs(a / a.sum() - b / b.sum()).sum())


def from_log(folder):
    log = (
        (Path(folder) / "track.log").read_text()
        + (Path(folder) / "track.time").read_text()
        if (Path(folder) / "track.time").exists()
        else (Path(folder) / "track.log").read_text()
    )
    gains = re.findall(r"Gained moisture: ([\d.]+)%", log)
    losses = re.findall(r"Lost moisture: ([\d.]+)%", log)
    calc = re.findall(r"calculating ([\d.]+) s", log)
    return gains[-1], losses[-1], calc[-1] if calc else "?"


two = total(sys.argv[1])
runs = {Path(f).name: total(Path(f) / "out") for f in sys.argv[2:]}
ref = runs.get("level22")
print(
    "| setup | e_track vs 2 layers | elsewhere vs 2 layers | elsewhere vs per level | gains | losses | calculating |"
)
print("|---|---|---|---|---|---|---|")
for name, e in runs.items():
    gains, losses, calc = from_log(Path(sys.argv[2]).parent / name)
    vs_ref = f"{elsewhere(e, ref):.1%}" if ref is not None else "-"
    print(
        f"| {name} | {float(e.sum() / two.sum()) - 1:+.1%} | {elsewhere(e, two):.1%} | {vs_ref} | {gains}% | {losses}% | {calc} s |"
    )
