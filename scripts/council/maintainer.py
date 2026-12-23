"""Track rain, prove it, and prove that the package is cheap to keep. Run from the root of the repository."""
import re
from importlib.metadata import requires
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam

DATA = Path("tests/test_data")
FILE = DATA / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
forcing = wam.open_forcing(FILE)
region = wam.region(DATA / "region_rhine.nc", forcing)
late = wam.during(forcing, "2022-08-31T12")

# 1. Everything the model does: one function, from a plain dataset to a plain dataset.
result = wam.track(forcing, rain=region * late)
result.to_netcdf("origin.nc")  # xarray's own method; the attributes hold the settings and a checksum of the code
shades = (result.found / result.found.max() * 9).round().astype(int).values  # a picture, also over ssh
print("\n".join("".join(" .:-=+*#%@"[s] for s in row) for row in shades))

# 2. The right amount of water was tagged, and all of it is accounted for. Computed here,
#    from the file, so that the model can't mark its own homework.
raw = xr.open_dataset(FILE)
area = np.cos(np.deg2rad(raw.latitude))  # relative; enough for ratios
rain = (raw.precip * xr.open_dataarray(DATA / "region_rhine.nc").fillna(0) * area).sel(time=slice("2022-08-31T13", None))
expected = float(rain.sum() * 3600)  # each value is the rain of the hour that ends at its time
kg = {name: float((result[name] * area).sum()) for name in ("tagged", "found", "edge", "appeared", "vanished", "in_air")}
accounted = kg["found"] + kg["edge"] + kg["in_air"] + kg["appeared"] - kg["vanished"]
print({name: f"{value / kg['tagged']:.2%}" for name, value in kg.items()})
assert abs(kg["tagged"] / expected - 1) < 1e-5, "tagged something else than the rain"
assert abs(accounted / kg["tagged"] - 1) < 1e-5, "water disappeared"
assert kg["found"] > 0, "nothing was tracked"

# 3. Wrong input is an error that says what is wrong, so that nobody has to ask the maintainer.
try:
    wam.open_forcing(raw.drop_vars("evap"))
except ValueError as error:
    assert "evap" in str(error), "the message doesn't name the problem"
else:
    raise AssertionError("tracked without evaporation")

# 4. The package tests its own tests: known answers, repeated with one line broken, in every file from the reader to
#    the budget. Users paste this table in a bug report.
checks = wam.exam(mistakes=True)
assert len(checks) >= 8, "too few known answers"
for check in checks:
    print(f"{check.name:20} passes: {check.passes}  notices: {', '.join(check.notices)}")
assert all(check.passes for check in checks)
broken = {mistake for check in checks for mistake in check.notices}
assert broken == {mistake.name for mistake in wam.MISTAKES}, "a mistake that nobody notices"
assert {mistake.file for mistake in wam.MISTAKES} == {"atmosphere", "forcing", "moves", "flow"}


# 5. The upkeep has a ceiling. Growing is possible, but only by raising these numbers in a PR.
def packages(name, seen):
    for line in requires(name) or []:
        needed = re.match(r"[\w.-]+", line)[0].lower().replace("_", "-")
        if "extra ==" not in line and "sys_platform" not in line and needed not in seen:
            seen.add(needed)
            packages(needed, seen)
    return seen


folder = Path(wam.__file__).parent
lines = sum(len(f.read_text().splitlines()) for f in folder.rglob("*.py") if "wings" not in f.parts)
others = packages("wam2layers", set())
print(f"{lines} lines of code, {len(others)} other packages")
assert lines <= 1800 and len(others) <= 10  # was 1600; the exam grew, see COUNCIL_NOTES.md
