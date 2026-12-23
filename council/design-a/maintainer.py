"""Track rain, prove it, and prove that the package is cheap to keep. Run from the repository root."""
import re
from importlib.metadata import requires
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam

FILE = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
weather = wam.read(FILE)
region = wam.region("tests/test_data/region_rhine.nc", weather)
late = weather.time.dt.hour >= 12

# 1. One function, from plain datasets to a plain dataset.
result = wam.track(weather, rain=region * late)
result.to_netcdf("origin.nc")
result.evaporation.sum("time").plot.imshow()  # xarray's own picture; no text map in the package

# 2. All tagged water is accounted for. Computed here, from the file itself.
raw = xr.open_dataset(FILE)
area = np.cos(np.deg2rad(raw.latitude))
rain = (raw.precip * region * area).sel(time=slice("2022-08-31T12", "2022-08-31T23")).sum(["latitude", "longitude"])
expected = float(((rain[1:].values + rain[:-1].values) / 2 * 3600).sum())
total = {name: float((result[name] * area).sum()) for name in ["tagged", "evaporation", "edge", "unexplained", "air"]}
print({name: f"{value / total['tagged']:.2%}" for name, value in total.items()})
assert abs(total["tagged"] / expected - 1) < 0.01, "tagged something else than the rain"
assert abs(sum(total.values()) / total["tagged"] - 2) < 1e-5, "water disappeared"
assert total["evaporation"] > 0, "nothing was tracked"

# 3. Wrong input is an error that says what is wrong.
raw.drop_vars("evap").to_netcdf("without.nc")
try:
    wam.read("without.nc")
except ValueError as error:
    assert "evap" in str(error), "the message doesn't name the problem"
else:
    raise AssertionError("read weather without evaporation")

# 4. The package tests its own tests.
checks = wam.exam()
assert len(checks) >= 5
for check in checks:
    print(f"{check.name:24} found {check.found:.6g}, expected {check.expected:.6g}; notices '{check.broken_part}': {check.notices}")
    assert check.passes and check.notices, check.name


# 5. The upkeep has a ceiling. This design asks for 2000 lines of Python and 11 packages, not 1000 and 10.
def packages(name, seen):
    for line in requires(name) or []:
        needed = re.match(r"[\w.-]+", line)[0].lower().replace("_", "-")
        if "extra ==" not in line and "sys_platform" not in line and needed not in seen:
            seen.add(needed)
            packages(needed, seen)
    return seen


if hasattr(wam, "__path__"):  # the prototype is not a package
    lines = sum(len(f.read_text().splitlines()) for f in Path(wam.__file__).parent.rglob("*.py"))
    others = packages("wam2layers", set())
    print(f"{lines} lines of code, {len(others)} other packages")
    assert lines <= 2000 and len(others) <= 11
