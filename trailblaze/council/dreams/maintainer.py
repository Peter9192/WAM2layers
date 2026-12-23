"""Track rain, prove it, and prove that the package is cheap to keep. Run from the repository root."""
import re
from importlib.metadata import requires
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers

DATA = Path("tests/test_data")
forcing = xr.open_dataset(DATA / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
region = xr.open_dataarray(DATA / "region_rhine.nc")
rain_period = slice("2022-08-31T12", "2022-08-31T23")

# 1. Everything the model does: one function, from plain datasets to a plain dataset.
result = wam2layers.track(forcing, region, tagged=rain_period, direction="backward")
result.to_netcdf("origin.nc")  # xarray's own method; its attributes hold version and settings
print(wam2layers.text_map(result.origin.sum("time")))  # a picture, also over ssh, no matplotlib

# 2. The right amount of water was tagged, and all of it is accounted for. Computed here,
#    from the input, so that the model can't mark its own homework.
area = np.cos(np.deg2rad(forcing.latitude))  # relative; enough for ratios
rain = (forcing.precip * region * area).sel(time=rain_period).sum(["latitude", "longitude"])
expected = float(((rain[1:].values + rain[:-1].values) / 2 * 3600).sum())
total = {name: float((result[name] * area).sum()) for name in ["tagged", "origin", "left", "created"]}
total["stored"] = float((result.stored.sum("layer") * area).sum())
accounted = total["origin"] + total["left"] + total["stored"] - total["created"]
print({name: f"{value / total['tagged']:.2%}" for name, value in total.items()})
assert abs(total["tagged"] / expected - 1) < 0.01, "tagged something else than the rain"
assert abs(accounted / total["tagged"] - 1) < 1e-5, "water disappeared"
assert total["origin"] > 0, "nothing was tracked"

# 3. Wrong input is an error that says what is wrong, so that nobody has to ask the maintainer.
try:
    wam2layers.track(forcing.rename(evap="e"), region, tagged=rain_period, direction="backward")
except ValueError as error:
    assert "evap" in str(error), "the message doesn't name the problem"
else:
    raise AssertionError("tracked without evaporation")

# 4. The package tests its own tests: known answers, repeated with one part of the model broken.
checks = wam2layers.selftest()  # users paste this table in a bug report
assert len(checks) >= 5, "too few checks to protect the balance, both limits, time and direction"
for check in checks:
    print(f"{check.name:30} passes: {check.passes}  notices '{check.broken_part}': {check.notices}")
    assert check.passes and check.notices, check.name
# 5. The upkeep has a ceiling. Growing is possible, but only by raising these numbers in a PR.
def packages(name, seen):
    for line in requires(name) or []:
        needed = re.match(r"[\w.-]+", line)[0].lower().replace("_", "-")
        if "extra ==" not in line and "sys_platform" not in line and needed not in seen:
            seen.add(needed)
            packages(needed, seen)
    return seen

lines = sum(len(f.read_text().splitlines()) for f in Path(wam2layers.__file__).parent.rglob("*.py"))
others = packages("wam2layers", set())
print(f"{lines} lines of code, {len(others)} other packages")
assert lines <= 1000 and len(others) <= 10
