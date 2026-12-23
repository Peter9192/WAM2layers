"""Can somebody else repeat my result, with only my box? Run from the root of the repository."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam
from wam2layers.wings import library as lib  # wing: records around functions of the core

desk = Path(tempfile.mkdtemp())
shutil.copytree("tests/test_data", desk / "mine")

# Register what I start from: where it comes from, and what others may do with it.
era5 = lib.register(desk / "mine/era5", source="doi:10.24381/cds.143582cf", licence="Copernicus", note="hourly, Rhine test area")
rhine = lib.register(desk / "mine/shape/Rhine.shp", source="WAM2layers test data", licence="Apache-2.0")

# A record is a function call written down: which function, which code, with what.
forcing = lib.run(wam.to_layers, lib.run(wam.open_atmosphere, era5, wam.recipes.era5), 2)
late = lib.run(wam.during, forcing, "2022-08-31T12")
tag = lib.run(xr.DataArray.__mul__, lib.run(wam.region, rhine, forcing), late)
result = lib.run(wam.track, forcing, rain=tag, mixing=3)
figure = lib.run(lib.picture, result, "found").save(desk / "sources.png")
# The same question is the same record; another question is another one.
assert lib.run(wam.track, forcing, rain=tag, mixing=3).id == result.id
assert lib.run(wam.track, forcing, rain=tag, mixing=0).id != result.id
# A figure on its own leads back to the result.
assert lib.open(desk / "sources.png").parent.id == result.id

# Put everything in a box, and lose the originals.
box = result.deposit(desk / "box", inputs="copy")
shutil.rmtree(desk / "mine")
recipe = (box / "recipe.json").read_text()
assert str(desk) not in recipe and str(Path.home()) not in recipe, "local path in the recipe"


# Somebody else computes it again, in a new process that knows nothing of my library.
def repeat(box, to):
    command = [sys.executable, "-m", "wam2layers.wings.library", "repeat", box, "--to", to]
    return subprocess.run([str(c) for c in command], cwd=desk, capture_output=True, text=True)


run = repeat(box, desk / "theirs")
assert run.returncode == 0, run.stderr
mine, theirs = (xr.open_dataset(folder / "result.nc") for folder in (box, desk / "theirs"))
assert mine.attrs["computed_at"] != theirs.attrs["computed_at"], "a copy, not a repetition"
for name in mine.data_vars:
    np.testing.assert_allclose(theirs[name], mine[name], rtol=1e-6, atol=1e-6 * float(abs(mine[name]).max()))

# Without wam2layers, the file is still understandable, and the water adds up.
assert all({"units", "long_name", "description"} <= set(v.attrs) for v in mine.data_vars.values())
kg = {k: float((mine[k] * mine.area).sum()) for k in ("tagged", "found", "in_air", "edge", "appeared", "vanished")}
kg["vanished"] *= -1
rain = kg.pop("tagged")
assert rain > 0 and kg["found"] > 0 and np.isclose(rain, sum(kg.values()), rtol=1e-6)

# This must go wrong: one changed byte in one input.
victim = next((box / "inputs").rglob("*_tp.nc"))
data = bytearray(victim.read_bytes())
data[len(data) // 2] ^= 1
victim.write_bytes(data)
run = repeat(box, desk / "tampered")
assert run.returncode != 0 and victim.name in run.stderr, "a changed input went unnoticed"

print(lib.cite(desk / "sources.png"), {k: f"{v / rain:.1%}" for k, v in kg.items()}, figure, sep="\n")
