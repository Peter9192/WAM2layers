"""Does the library notice what it should? Run in the root of base, with PYTHONPATH=designs/A/prototype."""
import shutil, subprocess, sys, tempfile, time, os
from pathlib import Path
import numpy as np
import xarray as xr
import wam2layers as wam

HERE, desk = Path(wam.__file__).parent, Path(tempfile.mkdtemp())
day = shutil.copy("tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc", desk)
library = wam.Library(desk / "shelf")


def wam_(*words, code=HERE):
    run = subprocess.run([sys.executable, "-m", "wam2layers", *map(str, words)], cwd=desk, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(code)})
    return run.returncode, (run.stdout + run.stderr).strip().splitlines()[-1]


def my_mixing(water, down):
    """A rule of my own."""
    return 2 * abs(down) + 1e-6 * np.minimum(water[1:], water[:-1])


weather = library.run(wam.read, library.register(day, source="test data of WAM2layers", licence="Copernicus"))
where = library.run(wam.region, [5, 47, 8, 50], weather, times=library.run(wam.during, weather, "2022-08-31T12", "2022-08-31T23"))
base = library.run(wam.track, weather, rain=where)

# Every setting counts. Writing down a default, or 3.0 for 3, doesn't.
others = dict(mixing=0, reach=0, longest_step=300, total=True)
ids = {base.id} | {library.run(wam.track, weather, rain=where, **{k: v}).id for k, v in others.items()}
print("different settings, different records:", len(ids) == 5)
print("same question, same record:", library.run(wam.track, weather, rain=where, mixing=3.0, total=False).id == base.id)
other_folder = Path(shutil.copytree(desk, tempfile.mkdtemp() + "/x")) / Path(day).name
print("another folder, same record:", wam.Library(desk / "s2").register(other_folder, source="?").id == weather.parent.id)

try:
    library.run(wam.track, weather, rain=where.data * 1)
except wam.RecordError as error:
    print("refused:", error)
extra = library.register(where.data * 0.5, source="made in my notebook", licence="CC-BY")
print("registered array: half the rain:", float(library.run(wam.track, weather, rain=extra).data.tagged.sum() / base.data.tagged.sum()))

own = library.run(wam.track, weather, rain=where, mixing=my_mixing)
box = own.deposit(desk / "own")
print("own rule, no trust:", wam_("repeat", box))
print("own rule, trust:   ", wam_("repeat", box, "--trust"))

# Somebody changes the model. Does the box notice, and can it still repeat itself?
box = base.deposit(desk / "box")
print("same package:", wam_("repeat", box))
changed = Path(shutil.copytree(HERE, desk / "changed"))
text = (changed / "model.py").read_text()
(changed / "model.py").write_text(text + "\n# a remark\n")
print("only a remark:", wam_("repeat", box, code=changed))
assert "return lambda water, down: strength * abs(down)" in text
(changed / "model.py").write_text(text.replace("strength * abs(down)", "0.9 * strength * abs(down)"))
print("10% less mixing:", wam_("repeat", box, code=changed))
print("the same, with the code in the box:", wam_("repeat", box, "--trust", code=changed))

# A figure, a page, and only addresses.
png = library.run(wam.picture, base, "evaporation").save(desk / "map.png")
print("from the figure:", wam_("repeat", png, "--inputs", desk))
print("without inputs: ", wam_("repeat", png))
hole, near = (library.run(wam.region, b, weather) for b in ([6, 49, 8, 51], [5, 48, 9, 52]))
flow = library.run(wam.Flow, weather, longest_step=3600)
page = library.run(wam.page, flow, hole, near).save(desk / "golf.html")
print("the game knows its weather:", wam.Library(desk / "s3").open(page, [desk]).id == library.run(wam.page, flow, hole, near).id)
(HERE.parent / "rain-golf.html").write_text(Path(page).read_text())

big = desk / "big"; big.write_bytes(os.urandom(2**28))
t = time.perf_counter(); library.register(big, source="noise"); print(f"checksum: {0.25 / (time.perf_counter() - t):.1f} GB/s")
t = time.perf_counter(); wam.track(weather.data, rain=where.data); a = time.perf_counter() - t
again = wam.Library(desk / "s4"); w = again.open(base.deposit(desk / "b2")); w.library.records
t = time.perf_counter(); w.keep(); print(f"track {a:.2f} s; the same with checksums, reading and writing {time.perf_counter() - t:.2f} s")
print("box:", {p.name: p.stat().st_size // 1000 for p in sorted(box.rglob('*')) if p.is_file()}, "kB")
