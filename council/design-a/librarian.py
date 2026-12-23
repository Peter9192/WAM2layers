"""Can somebody else repeat my result, with only my box? Run from the root of the repository."""
import shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import xarray as xr
import wam2layers as wam

desk = Path(tempfile.mkdtemp())
library = wam.Library(desk / "library")  # the only thing that reads and writes files
shutil.copytree("tests/test_data", desk / "mine")

# Register what I start from: where it comes from, and what others may do with it.
era5 = library.register(desk / "mine/era5", dataset="era5", source="doi:10.24381/cds.143582cf",
                        licence="Copernicus", note="hourly, Rhine test area")
rhine = library.register(desk / "mine/shape/Rhine.shp", kind="region", source="WAM2layers test data")

# A record is a function call written down: which function, which version of it, with what.
forcing = library.run(wam.fewer_layers, library.run(wam.era5, era5), 2)
late = library.run(wam.during, forcing, "2022-08-31T12:00", "2022-08-31T23:00")  # 0 or 1 in time
where = library.run(wam.region, rhine, forcing, times=late)
result = library.run(wam.track, forcing, rain=where, mixing=3, reach=300e3)
figure = library.run(wam.picture, result, "evaporation").save(desk / "sources.png")
# The same question is the same record; another question is another one.
assert library.run(wam.track, forcing, rain=where, mixing=3, reach=300e3).id == result.id
assert library.run(wam.track, forcing, rain=where, mixing=0, reach=300e3).id != result.id
# A figure on its own leads back to the result.
assert library.open(desk / "sources.png").parent.id == result.id

# Put everything in a box, and lose the originals.
box = result.deposit(desk / "box", inputs="copy")
shutil.rmtree(desk / "mine")
recipe = (box / "recipe.json").read_text()
assert str(desk) not in recipe and str(Path.home()) not in recipe, "local path in the recipe"

# Somebody else computes it again, in a new process that knows nothing of my library.
def repeat(box, to):
    command = [sys.executable, "-m", "wam2layers", "repeat", box, "--to", to]
    return subprocess.run([str(c) for c in command], cwd=desk, capture_output=True, text=True)

run = repeat(box, desk / "theirs")
assert run.returncode == 0, run.stderr
mine, theirs = (xr.open_dataset(folder / "result.nc") for folder in (box, desk / "theirs"))
assert mine.attrs["computed_at"] != theirs.attrs["computed_at"], "a copy, not a repetition"
for name in mine.data_vars:
    np.testing.assert_allclose(theirs[name], mine[name], rtol=1e-6, atol=1e-6 * float(abs(mine[name]).max()))

# Without wam2layers, the file is still understandable, and the water adds up.
assert all({"units", "long_name", "description"} <= set(v.attrs) for v in mine.data_vars.values())
total = {k: float((mine[k] * mine.area).sum()) for k in ("tagged", "evaporation", "air", "edge", "unexplained")}
rain = total.pop("tagged")
assert rain > 0 and total["evaporation"] > 0 and np.isclose(rain, sum(total.values()), rtol=1e-9)

# This must go wrong: one changed byte in one input.
victim = next((box / "inputs").rglob("*_tp.nc"))
data = bytearray(victim.read_bytes()); data[len(data) // 2] ^= 1; victim.write_bytes(data)
run = repeat(box, desk / "tampered")
assert run.returncode != 0 and victim.name in run.stderr, "a changed input went unnoticed"

print(library.cite(desk / "sources.png"), {k: f"{v / rain:.1%}" for k, v in total.items()}, figure, sep="\n")
