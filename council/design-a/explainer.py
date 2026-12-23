"""Where did the rain on the Rhine come from? See it move, and check what you see."""
import numpy as np
import xarray as xr

import wam2layers as wam

DATA = "tests/test_data/"

# Scene 1: nine cells in a row, 8 kg/m2 in each; a quarter moves on in each of two steps.
toy = wam.toy_weather(cells=9, water=8, moves=1 / 4, steps=2)
second = xr.zeros_like(toy.water.isel(time=0)) + 8 * (toy.longitude == toy.longitude[2])
paper = wam.track(toy, air=second, longest_step=3600)
np.testing.assert_allclose(paper.air.isel(layer=0, latitude=1)[2:6], [4.5, 3, 0.5, 0], atol=1e-9)

# Scene 2: the same function, with real weather. A film keeps every movement.
weather = wam.read(DATA + "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
tag = wam.region(DATA + "region_rhine.nc", weather) * (weather.time.dt.hour >= 12) * xr.ones_like(weather.rain)
flow = wam.Flow(weather, keep=99)
film = list(wam.film(flow, tag, backward=True))

for process, (equation, words) in wam.PROCESSES.items():  # page and docs read them here
    print(f"{process:12} {equation:34} {words}")
print(wam.explain(film[60], flow, latitude=50, longitude=6))  # the bookkeeping of one cell

largest = max(step.after.max() for step in film)
assert all((a.after == b.before).all() for a, b in zip(film[:-1], film[1:]))
gap = max(abs(s.after - s.before - sum(s.change.values())).max() for s in film)
assert gap < 1e-9 * largest, "water moved, but no process says why"
for name in ["wind", "layers", "mixing", "rain", "evaporation", "unexplained"]:  # hide one: we must notice
    hidden = max(abs(s.after - s.before - sum(v for k, v in s.change.items() if k != name)).max() for s in film)
    assert hidden > 1e-6 * largest, f"the check doesn't see {name}"
for step in film:  # no cell gives away more than it holds
    assert step.matrix.data.min() >= 0

# Scene 3: the same story, told by drops. Many drops together are the map.
result = flow.track(rain=tag, total=True)
sources = (result.evaporation * result.area).transpose("time", "latitude", "longitude").values.ravel()
sources = sources / float((result.tagged * result.area).sum())
error = [abs(wam.drops(flow, tag, n) - sources).sum() / 2 / sources.sum() for n in (10_000, 100_000)]
print(f"misplaced: {error[0]:.0%} with 10 000 drops, {error[1]:.0%} with 100 000")
assert error[1] < 0.15
assert 2.5 < error[0] / error[1] < 4

# Scene 4: one page, with three runs. It shows recorded numbers; it has no physics.
if hasattr(wam, "play"):  # wing: not in the prototype
    runs = {f"mixing {k}": wam.film(wam.Flow(weather, mixing=k), tag, backward=True) for k in (0, 3, 10)}
    page = wam.play(runs, drops=300, save="rhine.html")
    shown = page.read_back()["mixing 3"]
    np.testing.assert_allclose(shown[-1], film[-1].after, atol=page.rounding)
    assert page.rounding < 0.01 * largest and page.size < 10e6 and not page.links_to_load
